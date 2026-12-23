-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | A network block behind an Avalon-MM register map (docs/formats.md,
-- section 5), so a host processor can run a generated network: write the
-- inputs, START, read the outputs and the argmax (docs/design.md, "Avalon-MM
-- wrapper"). The map is that of SiliconBrain's engine, whose host tools run
-- generated networks unchanged.
--
-- Avalon-MM slave: 32 bit, word addresses (12 bit = 16 KiB), readLatency 1,
-- no waitrequest. Byte offsets:
--
-- >  0x0000 ID         RO  0x4E4E4334 ("NNC4")
-- >  0x0004 CTRL       WO  bit0 START (ignored while busy), bit1 OVERLAP (with START: accepted
-- >                         as soon as READY, also while the run before computes)
-- >  0x0008 STATUS     RO  bit0 BUSY, bit1 DONE, bit2 BUF, bit3 FILL, bit4 READY
-- >  0x000C NET_HASH   RO
-- >  0x0010 N_INPUTS   RO
-- >  0x0014 N_OUTPUTS  RO
-- >  0x0018 FORMAT     RO  [7:0] frac, [15:8] value bits, [23:16] layers, [31:24] lanes
-- >  0x001C CYCLES     RO  busy cycles of the last completed inference
-- >  0x0020 ARGMAX0    RO  first maximal output of buffer 0
-- >  0x0024 ARGMAX1    RO  same for buffer 1
-- >  0x0028 DONE_COUNT RO  completed inferences (wraps)
-- >  0x002C FEATURES   RO  bit0 INPUT_PACKED4 is there (0 in cores without this register),
-- >                         bit1 the inputs are pixels, 0..255 ('nnCoreAvalonPixels')
-- >  0x1000 + 4*i      RW  INPUT[i] of the FILL buffer (sign-extended; reads only while idle)
-- >                         (inputs of bi < 16 bits: bits 15..0 saturated to bi bits)
-- >  0x2000 + 4*o      RO  OUTPUT[o] of buffer 0
-- >  0x2800 + 4*o      RO  OUTPUT[o] of buffer 1
-- >  0x3000 + 4*k      WO  INPUT[2k] = bits 15..0, INPUT[2k+1] = bits 31..16
-- >  0x3800 + 4*k      WO  INPUT_PACKED4: INPUT[4k + j] = bits 8j+7..8j, signed, j = 0..3
-- >                         (only with FEATURES bit0: inputs of bi <= 8 bits, and at least
-- >                         two values, for an image of several channels two pixels, per beat)
--
-- Double buffering: input writes go to the FILL buffer at any time. START
-- (idle only) runs on FILL, makes it BUF and toggles FILL; the results go to
-- output buffer BUF and stay there until the second START after it.
--
-- Overlapping runs: the network takes a vector while it still computes the one
-- before, so a host that writes START and OVERLAP (3) need not wait for BUSY =
-- 0: READY says that the inputs of the last run are read (its buffer is free)
-- and at most one run is under way. Then BUF is the buffer of the run started
-- last, the run before it (if BUSY) uses the other one, and DONE_COUNT tells
-- which are finished. At most two runs are under way, so START k + 2 means that
-- run k is finished; its results stay until those of run k + 2 arrive, which is
-- not before the network has read (nearly) all inputs of k + 2.
--
-- Inside: the input buffers are 2 * pin banks of block RAM (stream value j in
-- bank j mod 2pin, row j div 2pin), so one beat of the network (pin values) is
-- one read of half the banks, and a packed write (2 values) goes to two banks.
-- INPUT[i] is stream value i, unless the network starts with an image of
-- several channels (@plane@ > 0 pixels per channel): then INPUT[i] is channel
-- i div plane of pixel i mod plane (ONNX's channel-major order), stream value
-- (i mod plane) * pin + i div plane (one pixel of pin channels per beat), so
-- bank (pixel mod 2) * pin + channel, row pixel div 2. Two consecutive inputs
-- still land in two different banks (and the four of an INPUT_PACKED4 word in
-- four, if the banks of a channel hold four consecutive pixels or, without
-- planes, there are four banks; the two sides of a plane's end never collide:
-- plane is a multiple of four then, checked by 'packed4'). With p pixels per beat ('Blocks.Wide';
-- pin = p * channels, p = plane / ni) the same with 2p pixels per row: bank
-- (pixel mod 2p) * channels + channel, row pixel div 2p.
-- After START the beats are read in order and sent to the network through a
-- 2-entry queue (RAM reads take a cycle; the queue keeps one beat per cycle
-- and holds beats while the network is not ready). The output beats go into
-- registers (2 buffers x nOut values; fine for small nOut such as MNIST's
-- 10). Argmax (first maximum wins, as the engine) in two stages, so no long
-- compare chain lands in one cycle: the maximum of a beat by a comparison
-- tree (log2 pe levels; the left, lower index wins ties), registered; the
-- next cycle compares it with the running maximum.
--
-- CYCLES counts the cycles from the one after START up to and including the
-- one in which the last output beat arrives: the network's latency plus
-- 'avalonOverhead'. A run ends (DONE, CYCLES) only when, in addition, the
-- network has taken every input beat: a CNN may not need the last input
-- pixels for its outputs (max pooling with floor), and the next run must not
-- start while they are still being sent. For a dense chain the last input
-- beat is taken long before the last output, so nothing changes there.
module Blocks.Avalon
  ( Header (..)
  , nnCoreAvalon
  , nnCoreAvalonPixels
  , avalonOverhead
  , coreId
  ) where

import Clash.Prelude
import Data.Maybe (isJust, isNothing)

import Blocks.Fixed (Value)
import Blocks.Stream (Block)

-- | Static values the host can read.
data Header = Header
  { hHash   :: BitVector 32
  , hFrac   :: Unsigned 8
  , hBits   :: Unsigned 8 -- ^ value width B (16, or less with --bits)
  , hLayers :: Unsigned 8
  , hLanes  :: Unsigned 8 -- ^ informational (nncore info): MACs of the widest layer, at most 255
  }

-- | ID register: "NNC4" (version 4 of the register map).
coreId :: BitVector 32
coreId = 0x4E4E4334

-- | Cycles CYCLES adds to the network's latency (Gen.Clash.latency, from its
-- first input beat to its last output beat): after START (cycle t) the first
-- input RAM read is issued in t+1, its data enters the queue in t+2, and the
-- network takes the first beat in t+3; CYCLES ends one cycle after the last
-- output beat (the second argmax stage).
avalonOverhead :: Int
avalonOverhead = 3

-- | Rows per bank and buffer: ceil(ni / 2).
type Rows ni = Div (ni + 1) 2

data RdSel pin = FromIn (Index (2 * pin)) | FromReg
  deriving (Generic, NFDataX)

data St ni pin nf pe bi = St
  { sFill   :: Bool                        -- ^ input buffer the bus writes
  , sBuf    :: Bool                        -- ^ buffer of the run started last
  , sRuns   :: Unsigned 2                  -- ^ runs under way (0 .. 2)
  , sRx     :: Bool                        -- ^ buffer of the run whose output beats arrive (next)
  , sDone   :: Bool
  , sFetch  :: Index (ni + 1)              -- ^ next input beat to read (ni: all read)
  , sFlight :: Maybe Bool                  -- ^ read issued last cycle: its half of the banks
  , sQ0     :: Maybe (Vec pin (Signed bi)) -- ^ queue head: the beat on the network's input
  , sQ1     :: Maybe (Vec pin (Signed bi))
  , sOutIx  :: Index nf                    -- ^ next output beat
  , sOut    :: Vec 2 (Vec nf (Vec pe Value)) -- ^ output buffers
  , sBeatMax :: Maybe (Value, Unsigned 16, Bool, Bool)
    -- ^ maximum of the beat that arrived last cycle, its output index, last beat?, buffer
  , sMaxV   :: Value                       -- ^ running argmax of this run
  , sMaxI   :: Unsigned 16
  , sArg    :: Vec 2 (Unsigned 16)         -- ^ ARGMAX per output buffer
  , sNow    :: Unsigned 32                 -- ^ free-running cycle counter
  , sStart  :: Vec 2 (Unsigned 32)         -- ^ sNow at the START of the run of each buffer
  , sLastCy :: Unsigned 32                 -- ^ CYCLES
  , sCount  :: Unsigned 32                 -- ^ DONE_COUNT
  , sOutEnd :: Bool                        -- ^ the oldest run's last output beat has arrived (it ends when all its input is taken)
  , sRdSel  :: RdSel pin                   -- ^ source of the read data (readLatency 1)
  , sRdReg  :: BitVector 32
  }
  deriving (Generic, NFDataX)

-- | The wrapper: a header, the network (input beats of pin values of bi bits,
-- ni per vector; output beats of pe 16-bit values, nf per vector), then the
-- Avalon-MM slave ports: address (words), read, write, writedata -> readdata.
nnCoreAvalon
  :: forall ni pin nf pe plane bi dom.
     ( HiddenClockResetEnable dom
     , KnownNat ni, KnownNat pin, KnownNat nf, KnownNat pe, KnownNat plane, KnownNat bi
     , 1 <= ni, 1 <= pin, 1 <= nf, 1 <= pe, 1 <= bi, bi <= 16 )
  => Header
  -> Block dom (Vec pin (Signed bi)) (Vec pe Value)
  -> Signal dom (BitVector 12) -> Signal dom Bit -> Signal dom Bit -> Signal dom (BitVector 32)
  -> Signal dom (BitVector 32)
nnCoreAvalon = nnCore @ni @pin @nf @pe @plane @bi False

-- | 'nnCoreAvalon' for a network whose inputs are pixels, 0..255 (a gate
-- network, 'Blocks.Gates'): INPUT and the packed writes take 0..255 (values
-- outside are clamped), INPUT_PACKED4 four unsigned bytes; INPUT reads give
-- 0..255. The outputs are as always.
nnCoreAvalonPixels
  :: forall ni pin nf pe dom.
     ( HiddenClockResetEnable dom, KnownNat ni, KnownNat pin, KnownNat nf, KnownNat pe
     , 1 <= ni, 1 <= pin, 1 <= nf, 1 <= pe )
  => Header
  -> Block dom (Vec pin (Unsigned 8)) (Vec pe Value)
  -> Signal dom (BitVector 12) -> Signal dom Bit -> Signal dom Bit -> Signal dom (BitVector 32)
  -> Signal dom (BitVector 32)
nnCoreAvalonPixels hdr net = nnCore @ni @pin @nf @pe @0 @8 True hdr (\(i, r) -> net (fmap (fmap (map bitCoerce)) i, r))

-- | Both; pixels: a stored input is the bit pattern of an unsigned byte.
nnCore
  :: forall ni pin nf pe plane bi dom.
     ( HiddenClockResetEnable dom
     , KnownNat ni, KnownNat pin, KnownNat nf, KnownNat pe, KnownNat plane, KnownNat bi
     , 1 <= ni, 1 <= pin, 1 <= nf, 1 <= pe, 1 <= bi, bi <= 16 )
  => Bool
  -> Header
  -> Block dom (Vec pin (Signed bi)) (Vec pe Value)
  -> Signal dom (BitVector 12) -> Signal dom Bit -> Signal dom Bit -> Signal dom (BitVector 32)
  -> Signal dom (BitVector 32)
nnCore pixels hdr net addr _rd wr wdata = readdata
  where
    (rdAddr, bankWr, netIn, readdata) =
      unbundle (mealy step s0 (bundle (addr, bitToBool <$> wr, wdata, bundle ramRd, netOut, netReady)))
    (netOut, netReady) = net (netIn, pure True)

    -- one block RAM per bank: 2 buffers x Rows ni rows, common read address
    ramRd :: Vec (2 * pin) (Signal dom (Signed bi))
    ramRd = map (blockRam (replicate (SNat @(2 * Rows ni)) 0) rdAddr) (unbundle bankWr)

    nIn = natToNum @(ni * pin) :: Unsigned 16
    nOut = natToNum @(nf * pe) :: Unsigned 16
    nBanks = natToNum @(2 * pin) :: Unsigned 16

    plane = natToNum @plane :: Unsigned 16
    -- pixels per input beat (1, 2 or 4; used only if plane > 0)
    perBeat = max 1 (plane `div` natToNum @ni) :: Unsigned 16
    -- INPUT_PACKED4: inputs of at most 8 bits, four consecutive ones in four banks
    packed4 = natToNum @bi <= (8 :: Unsigned 16)
      && (if plane == 0 then nBanks >= 4 else perBeat >= 2 && plane `mod` 4 == 0) :: Bool

    s0 :: St ni pin nf pe bi
    s0 = St False False 0 False False maxBound Nothing Nothing Nothing 0 (repeat (repeat (repeat 0)))
            Nothing minBound 0 (repeat 0) 0 (repeat 0) 0 0 False FromReg 0

    -- the first of two (value, index) pairs with the larger value (ties: the first)
    firstMax :: (Value, Unsigned 16) -> (Value, Unsigned 16) -> (Value, Unsigned 16)
    firstMax a b = if fst b > fst a then b else a

    -- row r of buffer b
    rowAddr :: Bool -> Unsigned 16 -> Index (2 * Rows ni)
    rowAddr b r = (if b then natToNum @(Rows ni) else 0) + fromIntegral r

    step s (a, w, wd, ram, nOutBeat, nRdy) = (s', (rdA, wrs, sQ0 s, rdData))
      where
        -- ---- Bus decode (as the engine) ------------------------------------
        region = slice d11 d10 a
        idx = unpack (zeroExtend (slice d9 d0 a)) :: Unsigned 16
        inInput = region == 1 && idx < nIn
        outBuf = testBit idx 9
        outIx = idx .&. 511
        inOutput = region == 2 && outIx < nOut
        loI = shiftL idx 1
        inPacked = region == 3 && not (testBit idx 9) && loI < nIn
        -- four inputs of 8 bits per word
        lo4 = shiftL (idx .&. 511) 2
        inPacked4 = packed4 && region == 3 && testBit idx 9 && lo4 < nIn
        bytes = map (if pixels then resize else narrow . resize) (reverse (unpack wd :: Vec 4 (Signed 8)))
        hiValid = loI + 1 < nIn
        loHalf = narrow (unpack (slice d15 d0 wd) :: Value)
        hiHalf = narrow (unpack (slice d31 d16 wd) :: Value)
        busy = sRuns s /= 0
        -- the inputs of the last run are read (the rest is in the queue)
        ready = not busy || (sRuns s == 1 && sFetch s == maxBound)
        start = w && region == 0 && idx == 1 && testBit wd 0 && (not busy || (testBit wd 1 && ready))

        -- ---- Input bank writes (FILL buffer, any time) ---------------------
        -- input i: bank and row of its stream value (see the module comment)
        bankOf i
          | plane == 0 = fromIntegral (i `mod` nBanks) :: Index (2 * pin)
          | otherwise = fromIntegral (((i `mod` plane) `mod` (2 * perBeat)) * (natToNum @pin `div` perBeat) + i `div` plane)
        rowOf i
          | plane == 0 = i `div` nBanks
          | otherwise = (i `mod` plane) `div` (2 * perBeat)
        wr1 i v = Just (rowAddr (sFill s) (rowOf i), v)
        -- a single write, or a packed one (two consecutive inputs: two different banks)
        wrs = map bankWrite indicesI
        bankWrite j
          | w && inInput && bankOf idx == j = wr1 idx loHalf
          | w && inPacked && bankOf loI == j = wr1 loI loHalf
          | w && inPacked && hiValid && bankOf (loI + 1) == j = wr1 (loI + 1) hiHalf
          | w && inPacked4 = foldr (pick4 j) Nothing (zip (iterateI (+ 1) lo4) bytes)
          | otherwise = Nothing
        pick4 j (i, v) rest = if i < nIn && bankOf i == j then wr1 i v else rest

        -- ---- Feed: input RAM -> queue -> network ---------------------------
        pop = isJust (sQ0 s) && nRdy
        arrived = (\half -> selectHalf half ram) <$> sFlight s
        (q0a, q1a) = if pop then (sQ1 s, Nothing) else (sQ0 s, sQ1 s)
        (q0', q1') = case arrived of
          Nothing -> (q0a, q1a)
          Just v -> if isJust q0a then (q0a, Just v) else (Just v, Nothing)
        occ = (if isJust q0' then 1 else 0) + (if isJust q1' then 1 else 0) :: Unsigned 2
        fetchIx = fromIntegral (sFetch s) :: Unsigned 16
        issue = busy && sFetch s /= maxBound && occ <= 1
        rdA
          | busy = rowAddr (sBuf s) (fetchIx `shiftR` 1)
          | otherwise = rowAddr (sFill s) (if inInput then rowOf idx else 0)

        -- ---- Collect: output beats -> output buffer, argmax stage 1 -------
        (beatMax', outIx', rx', out') = case nOutBeat of
          Just beat | busy ->
            let base = fromIntegral (sOutIx s) * natToNum @pe :: Unsigned 16
                (bv, bk) = leToPlus @1 @pe (fold firstMax (zip beat (iterateI (+ 1) 0)))
                lastB = sOutIx s == maxBound
                bufIx = if sRx s then 1 else 0 :: Index 2
             in ( Just (bv, base + bk, lastB, sRx s)
                , if lastB then 0 else sOutIx s + 1
                , sRx s /= lastB
                , replace bufIx (replace (sOutIx s) beat (sOut s !! bufIx)) (sOut s) )
          _ -> (Nothing, sOutIx s, sRx s, sOut s)

        -- ---- Argmax stage 2: the beat's maximum against the running one ----
        (maxV', maxI', lastBeat, argBuf) = case sBeatMax s of
          Just (bv, bi, lastB, b) | bv > sMaxV s -> (bv, bi, lastB, b)
                                  | otherwise -> (sMaxV s, sMaxI s, lastB, b)
          Nothing -> (sMaxV s, sMaxI s, False, False)

        -- ---- End of the oldest run: last output beat, and every input beat taken --
        -- (if a newer run is under way, the oldest one's inputs are read; what is
        -- left of them in the queue does not change its outputs)
        allIn = sFetch s == maxBound && isNothing (sFlight s) && isNothing q0a && isNothing q1a
        taken = sRuns s == 2 || allIn
        finish = busy && (lastBeat || sOutEnd s) && taken
        oldest = if (sRuns s == 2) /= sBuf s then 1 else 0 :: Index 2

        -- ---- Registers and read data ---------------------------------------
        status = zeroExtend (pack (ready, sFill s, sBuf s, sDone s && not busy, busy)) :: BitVector 32
        regRead = case (region, idx) of
          (0, 0) -> coreId
          (0, 2) -> status
          (0, 3) -> hHash hdr
          (0, 4) -> zeroExtend (pack nIn)
          (0, 5) -> zeroExtend (pack nOut)
          (0, 6) -> pack (hLanes hdr) ++# pack (hLayers hdr) ++# pack (hBits hdr) ++# pack (hFrac hdr)
          (0, 7) -> pack (sLastCy s)
          (0, 8) -> zeroExtend (pack (sArg s !! (0 :: Int)))
          (0, 9) -> zeroExtend (pack (sArg s !! (1 :: Int)))
          (0, 10) -> pack (sCount s)
          (0, 11) -> (if packed4 then 1 else 0) .|. (if pixels then 2 else 0)
          _ | inOutput ->
                let o = outIx
                    g = o `div` natToNum @pe
                    k = o `mod` natToNum @pe
                    ob = sOut s !! (if outBuf then 1 else 0 :: Index 2)
                 in pack (resize ((ob !! g) !! k) :: Signed 32)
          _ -> 0
        rdSel'
          | not busy && inInput = FromIn (bankOf idx)
          | otherwise = FromReg
        rdData = case sRdSel s of
          FromIn j | pixels -> pack (resize (ram !! j) :: Signed 32) .&. 0xFF
                   | otherwise -> pack (resize (ram !! j) :: Signed 32)
          FromReg -> sRdReg s

        base' = s { sQ0 = q0', sQ1 = q1'
                  , sFlight = if issue then Just (testBit fetchIx 0) else Nothing
                  , sFetch = if issue then sFetch s + 1 else sFetch s
                  , sOut = out', sOutIx = outIx', sRx = rx', sBeatMax = beatMax'
                  , sMaxV = if lastBeat then minBound else maxV', sMaxI = if lastBeat then 0 else maxI'
                  , sArg = if lastBeat then replace (if argBuf then 1 else 0 :: Index 2) maxI' (sArg s) else sArg s
                  , sOutEnd = if finish then sOutEnd s && lastBeat else sOutEnd s || lastBeat
                  , sNow = sNow s + 1
                  , sRuns = sRuns s + (if start then 1 else 0) - (if finish then 1 else 0)
                  , sDone = not start && (finish || sDone s)
                  , sLastCy = if finish then sNow s - sStart s !! oldest else sLastCy s
                  , sCount = if finish then sCount s + 1 else sCount s
                  , sRdSel = rdSel', sRdReg = regRead }

        s'
          | start = base' { sBuf = sFill s, sFill = not (sFill s), sFetch = 0
                          , sStart = replace (if sFill s then 1 else 0 :: Index 2) (sNow s) (sStart s) }
          | otherwise = base'

    -- an input written over the bus, saturated to bi bits (16: unchanged)
    narrow :: Value -> Signed bi
    narrow v
      | pixels = if v < 0 then 0 else if v > 255 then -1 else unpack (resize (pack v))
      | v > resize (maxBound :: Signed bi) = maxBound
      | v < resize (minBound :: Signed bi) = minBound
      | otherwise = resize v

    -- the pin values of a beat from half h of the banks
    selectHalf :: Bool -> Vec (2 * pin) (Signed bi) -> Vec pin (Signed bi)
    selectHalf h v = let (lo, hi) = splitAt (SNat @pin) v in if h then hi else lo
