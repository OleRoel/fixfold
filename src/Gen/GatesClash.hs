-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | A gate network as a Clash design (docs/formats.md, section 6): one
-- streaming pipeline, one pixel per cycle, of 'Blocks.Window' (padding,
-- windows, pooling on bits) and 'Blocks.Gates' (thresholds, kernels, the
-- linear layer). Same exports as 'Gen.Clash' writes, so the golden test and
-- the measurement of the cycle counts work on it.
module Gen.GatesClash
  ( GateOpts (..)
  , defaultPar
  , gatesProblem
  , renderGatesClash
  ) where

import Data.List (intercalate)
import Numeric (showHex)
import qualified Data.Vector.Unboxed as U

import Gen.Gates
import Gen.Quant (Fmt (..), QLayer (..))
import Onnx.Gates (GateConv (..), gateOutSize)

data GateOpts = GateOpts
  { goModule :: String
  , goSource :: String
  , goPar    :: Int -- ^ bits per cycle of the linear layer (a power of two that divides the last convolution's kernels)
  , goInBeat :: Int -- ^ pixels per beat: 1, 2 or 4
  , goNNCore :: Bool -- ^ also NNCore.hs ('Blocks.Avalon.nnCoreAvalonPixels')
  , goCycles :: Maybe (Int, Int) -- ^ latency, cycles per image (measured)
  , goCoreCycles :: Maybe Int -- ^ CYCLES over the bus (measured)
  }

-- | The fewest bits per cycle with which the linear layer keeps up with the
-- first convolution (padding included), for p pixels per beat.
defaultPar :: Int -> QGateNet -> Int
defaultPar inBeat n = case [p | p <- divisors, gateFeatures n `div` p <= pixels] of
  p : _ -> p
  [] -> last (1 : divisors)
  where
    divisors = [p | e <- [0 .. 12 :: Int], let p = 2 ^ e, lastKernels n `mod` p == 0]
    pixels = maximum (1 : [(gcH c + 2 * (gcK c `div` 2)) * (if inBeat > 1 then gcW c `div` inBeat + 1 else gcW c + 2 * (gcK c `div` 2)) | c <- take 1 (qgConvs n)])

lastKernels :: QGateNet -> Int
lastKernels n = maximum (1 : map gcO (take 1 (reverse (qgConvs n))))

-- | Why the Clash target cannot take a network or an option, if it cannot.
gatesProblem :: GateOpts -> QGateNet -> Maybe String
gatesProblem o n
  | any ((/= 3) . gcDepth) (qgConvs n) = Just "the Clash target has kernels of depth 3 only (7 gates)"
  | goPar o < 1 || 2 ^ log2 (goPar o) /= goPar o || lastKernels n `mod` goPar o /= 0 =
      Just ("--simd " ++ show (goPar o) ++ ": must be a power of two that divides the " ++ show (lastKernels n) ++ " kernels of the last convolution")
  | goInBeat o `notElem` [1, 2, 4] = Just ("--in-beat " ++ show (goInBeat o) ++ ": a gate network takes 1, 2 or 4 pixels per beat")
  | goInBeat o > 1, c : _ <- qgConvs n, not (wideOk (goInBeat o) c) =
      Just ("--in-beat " ++ show (goInBeat o) ++ ": needs a first convolution with 2x2 pooling, an image width it divides and a kernel of at most "
              ++ show (goInBeat o `div` 2 * 2 + 1) ++ "x" ++ show (goInBeat o `div` 2 * 2 + 1))
  | otherwise = Nothing

-- | Whether a convolution can take p pixels per beat ('Blocks.Wide').
wideOk :: Int -> GateConv -> Bool
wideOk p c = gcPool c == 2 && gcW c `mod` p == 0 && gcH c >= 2 && 2 * (gcK c `div` 2) <= p

log2 :: Int -> Int
log2 v = length (takeWhile (< v) (iterate (* 2) 1))

renderGatesClash :: GateOpts -> Fmt -> QGateNet -> [(FilePath, String)]
renderGatesClash o fmt n = (m ++ ".hs", unlines top) : [("NNCore.hs", unlines nncore) | goNNCore o] ++ [(m ++ ".linear.weights", rom)]
  where
    m = goModule o
    l = qgLinear n
    (nOut, nFeat, par) = (qOut l, qIn l, goPar o)
    chans = lastKernels n
    positions = nFeat `div` chans
    steps = chans `div` par
    bits = fmtBits fmt
    (lat, thr) = maybe (0, 0) id (goCycles o)
    np = length (qgThresholds n)
    weight k i = qW l U.! (k * nFeat + i)
    -- the largest value a partial sum can take, and its bits
    bound = maximum [ abs (qB l U.! k) + max (part k id) (part k negate) | k <- [0 .. nOut - 1] ]
    part k f = sum [max 0 (f (weight k i)) | i <- [0 .. nFeat - 1]]
    accBits = maximum [log2 (bound + 1) + 1, bits + log2 par]
    -- word (position q, step t): output-major the weights of the channels t * par ..; ONNX has channel * positions + q
    romRows = [ [weight k (c * positions + q) | k <- [0 .. nOut - 1], c <- [t * par .. (t + 1) * par - 1]]
              | q <- [0 .. positions - 1], t <- [0 .. steps - 1] ]
    -- (a one-word ROM gets a second line, see Blocks.Rom.blobRom)
    rom = unlines (map (unwords . map show) (romRows ++ [replicate (nOut * par) 0 | length romRows == 1]))
    convs = zip [1 :: Int ..] (qgConvs n)
    -- pixels per beat into every convolution: 4 -> 2 -> 1 with the poolings; back to 1 where a convolution cannot
    beats = go' (goInBeat o) (qgConvs n)
    go' p (c : cs) = let p' = if wideOk p c then p else 1 in p' : go' (max 1 (p' `div` 2)) cs
    go' _ [] = []
    wideConvs = [(k, c, p, next) | ((k, c), p, next) <- zip3 convs beats (drop 1 beats ++ [1])]
    lit fs = let s = concat [bin w v | (v, w) <- fs] in "(0b" ++ s ++ " :: BitVector " ++ show (length s) ++ ")"
    bin w v = [if odd (v `div` 2 ^ b) then '1' else '0' | b <- [w - 1, w - 2 .. 0 :: Int]]
    -- the window has element (row * K + column) * C + channel
    kernelTable (k, c) =
      let (kk, kc) = (gcK c, gcC c)
          size = kk * kk * kc
          w = max 1 (log2 size)
          one j = [(r * kc + ch, w) | v <- U.toList (U.slice (j * 8) 8 (gcLeaves c)), let (ch, r) = v `divMod` (kk * kk)]
                    ++ [(g, 4) | g <- U.toList (U.slice (j * 7) 7 (gcGates c))]
       in [ ""
          , "-- | Convolution " ++ show k ++ ": per kernel its 8 leaves (window indices), then its gates."
          , "kernels" ++ show k ++ " :: Vec " ++ show (gcO c) ++ " (Kernel " ++ show size ++ ")"
          , "kernels" ++ show k ++ " = $(listToVecTH [" ++ intercalate "\n  , " [lit (one j) | j <- [0 .. gcO c - 1]] ++ "]) & map unpack" ]
    wide (k, c, p, next)
      | p == 1 = convLines (k, c)
      | otherwise =
          let (kk, z) = (gcK c, gcK c `div` 2)
              (hc, wc, m2) = (gcH c `div` 2 * 2, gcW c, p `div` 2)
              nums = concatMap (\v -> " @" ++ show v)
           in ["  |> padWide" ++ nums [p, z, gcH c, gcW c, gcC c] | z > 0]
                ++ ["  |> windowWide" ++ nums [p, kk, gcH c + 2 * z, if z > 0 then gcW c + p else gcW c, gcC c, hc, wc]]
                ++ ["  |> mapS (kernelsWide" ++ nums [p] ++ " kernels" ++ show k ++ ")"]
                ++ ["  |> maxPoolWide" ++ nums [m2, hc, wc, gcO c]]
                ++ ["  |> narrow" ++ nums [4, m2, gcO c] | m2 > next]
    convLines (k, c) =
      let (kk, p, q) = (gcK c, gcK c `div` 2, gcPool c)
          (h', w') = gateOutSize c
          (hc, wc) = (h' * q, w' * q) -- the rows and columns the pooling uses
          nums = concatMap (\v -> " @" ++ show v)
       in ["  |> pad" ++ nums [p, gcH c, gcW c, gcC c] | p > 0]
            ++ ["  |> slidingWindowCrop" ++ nums [kk, gcH c + 2 * p, gcW c + 2 * p, gcC c, hc, wc]]
            ++ ["  |> mapS (kernels kernels" ++ show k ++ ")"]
            ++ [if q > 1 then "  |> maxPool" ++ nums [q, hc, wc, gcO c] else "  |> skid"]
    top =
      [ "{-# LANGUAGE NoImplicitPrelude #-}"
      , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}"
      , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}"
      , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}"
      , "{-# OPTIONS_GHC -fconstraint-solver-iterations=20 #-}"
      , ""
      , "-- | Generated by fixfold from " ++ goSource o ++ ". Do not edit."
      , "-- Output of fixfold: use it, and the hardware built from it, under terms of your choice"
      , "-- (fixfold Output Exception)."
      , "--"
      , "-- A logic gate network, hash 0x" ++ showHex (gateHash fmt n) "" ++ " (docs/formats.md, section 6)."
      ]
        ++ ["-- " ++ d | d <- describeGates fmt n]
        ++
      [ "-- Input: " ++ show (goInBeat o) ++ " pixel(s) (0..255) per beat; output: one beat of " ++ show nOut ++ " values, 16 bit, " ++ show (fmtFrac fmt) ++ " fractional bits."
      , "module " ++ m
          ++ " (topEntity, net, InBeats, OutBeats, InPlane, netHash, fracBits, valueBits, layerCount, maxMacs, throughputCycles, latencyCycles) where"
      , ""
      , "import Clash.Prelude"
      , "import Data.Function ((&))"
      , ""
      , "import Blocks.Domain (Dom100)"
      , "import Blocks.Fixed (Value)"
      , "import Blocks.Gates (Kernel, bitLinear, " ++ (if 1 `elem` beats then "kernels, " else "") ++ (if any (> 1) beats then "kernelsWide, " else "") ++ "planes)"
      , "import Blocks.Rom (blobRom, loadRomB)"
      , "import Blocks.Stream (Block, mapS, " ++ (if any ((== 1) . gcPool) (qgConvs n) then "skid, " else "") ++ "(|>))"
      ]
        ++ ["import Blocks.Wide (" ++ intercalate ", " (["maxPoolWide"] ++ ["narrow" | or [p `div` 2 > x | (_, _, p, x) <- wideConvs]] ++ ["padWide" | or [p > 1 && gcK c > 1 | (_, c, p, _) <- wideConvs]] ++ ["windowWide"]) ++ ")" | any (> 1) beats]
        ++ ["import Blocks.Window (" ++ intercalate ", " (["maxPool" | any ((> 1) . gcPool) narrows] ++ ["pad" | any ((> 1) . gcK) narrows] ++ ["slidingWindowCrop"]) ++ ")" | not (null narrows)]
        ++
      [ ""
      , "net :: HiddenClockResetEnable dom => Block dom (Vec " ++ show (goInBeat o) ++ " (Unsigned 8)) (Vec " ++ show nOut ++ " Value)"
      , "net ="
      , "  mapS (planes thresholds)"
      ]
        ++ concatMap wide wideConvs
        ++
      [ "  -- " ++ show positions ++ " positions, " ++ show steps ++ " cycles each, " ++ show par ++ " bits per cycle"
      , "  |> bitLinear @" ++ intercalate " @" (map show [positions, steps, log2 par, nOut, bits, accBits])
      , "      (blobRom $(loadRomB " ++ show bits ++ " " ++ show (nOut * par) ++ " " ++ show (m ++ ".linear.weights") ++ ")) bias"
      , ""
      , "thresholds :: Vec " ++ show np ++ " (Unsigned 8)"
      , "thresholds = " ++ concat [show t ++ " :> " | t <- qgThresholds n] ++ "Nil"
      ]
        ++ concatMap kernelTable convs
        ++
      [ ""
      , "bias :: Vec " ++ show nOut ++ " (Signed " ++ show accBits ++ ")"
      , "bias = " ++ concat ["(" ++ show b ++ ") :> " | b <- U.toList (qB l)] ++ "Nil"
      , ""
      , "-- | The network hash (the hash line of a golden file)."
      , "netHash :: Integer"
      , "netHash = 0x" ++ showHex (gateHash fmt n) ""
      , ""
      , "-- | Fractional bits of the weights and outputs, and the weights' width."
      , "fracBits, valueBits :: Int"
      , "fracBits = " ++ show (fmtFrac fmt)
      , "valueBits = " ++ show bits
      , ""
      , "-- | Beats per image and per output; InPlane 0: input i of the network is stream value i."
      , "type InBeats = " ++ show (gateIn n `div` goInBeat o)
      , "type OutBeats = 1"
      , "type InPlane = 0"
      , ""
      , "-- | Convolutions and the linear layer; no multipliers."
      , "layerCount, maxMacs :: Int"
      , "layerCount = " ++ show (length convs + 1)
      , "maxMacs = 0"
      , ""
      , "-- | Cycles between images, and from an image's first pixel to its output, without stalls"
      , "-- (measured by fixfold generate in simulation)."
      , "throughputCycles, latencyCycles :: Int"
      , "throughputCycles = " ++ show thr
      , "latencyCycles = " ++ show lat
      , ""
      , "topEntity"
      , "  :: Clock Dom100 -> Reset Dom100 -> Enable Dom100"
      , "  -> Signal Dom100 (Maybe (Vec " ++ show (goInBeat o) ++ " (Unsigned 8))) -- ^ input stream"
      , "  -> Signal Dom100 Bool -- ^ ready from downstream"
      , "  -> (Signal Dom100 (Maybe (Vec " ++ show nOut ++ " Value)), Signal Dom100 Bool)"
      , "topEntity = exposeClockResetEnable (curry net)"
      , "{-# NOINLINE topEntity #-}"
      , "{-# ANN topEntity"
      , "  (Synthesize"
      , "    { t_name = " ++ show (snake m)
      , "    , t_inputs = [PortName \"clk\", PortName \"rst\", PortName \"en\", PortName \"in_data\", PortName \"out_ready\"]"
      , "    , t_output = PortProduct \"\" [PortName \"out_data\", PortName \"in_ready\"]"
      , "    }) #-}"
      ]
    narrows = [c | (_, c, 1, _) <- wideConvs]
    nncore =
      [ "{-# LANGUAGE NoImplicitPrelude #-}"
      , ""
      , "-- | Generated by fixfold from " ++ goSource o ++ ". Do not edit."
      , "-- Output of fixfold: use it, and the hardware built from it, under terms of your choice"
      , "-- (fixfold Output Exception)."
      , "--"
      , "-- The gate network of " ++ m ++ " behind fixfold's Avalon-MM register map (Blocks.Avalon,"
      , "-- docs/formats.md section 5; the inputs are pixels, 0..255): entity nn_core."
      , "module NNCore (topEntity, core, expectedCycles, cyclesMeasured) where"
      , ""
      , "import Clash.Prelude"
      , ""
      , "import Blocks.Avalon (Header (..), nnCoreAvalonPixels)"
      , "import Blocks.Domain (Dom100)"
      , "import qualified " ++ m ++ " as N"
      , ""
      , "-- | CYCLES register value of every inference, measured over the bus (fixfold generate)."
      , "expectedCycles :: Int"
      , "expectedCycles = " ++ show (maybe 0 id (goCoreCycles o))
      , ""
      , "cyclesMeasured :: Bool"
      , "cyclesMeasured = True"
      , ""
      , "core"
      , "  :: HiddenClockResetEnable dom"
      , "  => Signal dom (BitVector 12) -> Signal dom Bit -> Signal dom Bit"
      , "  -> Signal dom (BitVector 32) -> Signal dom (BitVector 32)"
      , "core = nnCoreAvalonPixels @N.InBeats @_ @N.OutBeats hdr N.net"
      , "  where"
      , "    hdr = Header (fromInteger N.netHash) (fromIntegral N.fracBits) (fromIntegral N.valueBits) (fromIntegral N.layerCount) 0"
      , ""
      , "topEntity"
      , "  :: Clock Dom100 -> Reset Dom100"
      , "  -> Signal Dom100 (BitVector 12) -> Signal Dom100 Bit -> Signal Dom100 Bit"
      , "  -> Signal Dom100 (BitVector 32) -> Signal Dom100 (BitVector 32)"
      , "topEntity clk rst = withClockResetEnable clk rst enableGen core"
      , "{-# OPAQUE topEntity #-}"
      , "{-# ANN topEntity"
      , "  (Synthesize"
      , "    { t_name   = \"nn_core\""
      , "    , t_inputs = [ PortName \"clk\", PortName \"reset\""
      , "                 , PortName \"avs_address\", PortName \"avs_read\""
      , "                 , PortName \"avs_write\", PortName \"avs_writedata\" ]"
      , "    , t_output = PortName \"avs_readdata\""
      , "    }) #-}"
      ]
    snake = concatMap (\c -> if c `elem` ['A' .. 'Z'] then ['_', toEnum (fromEnum c + 32)] else [c]) . lowerFirst
    lowerFirst (c : cs) | c `elem` ['A' .. 'Z'] = toEnum (fromEnum c + 32) : cs
    lowerFirst cs = cs
