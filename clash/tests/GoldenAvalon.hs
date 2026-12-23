-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -Wno-incomplete-uni-patterns -Wno-x-partial #-}

-- | Bus-level golden test of the generated NNCore (fixfold generate --top
-- nncore: the network behind 'Blocks.Avalon', docs/formats.md section 5):
-- a host's bus sequence, checked against a golden file.
--
-- > golden-avalon GOLDEN.txt [VECTORS]
--
-- As the host's fast path: while vector k computes, the results of k-1 are
-- read and vector k+1 is written into the other input buffer; odd vectors use
-- the packed input window, even ones one write per input (every third one INPUT_PACKED4, if the
-- core has it; the overlapping run uses only that then). Checked: ID, HASH,
-- CYCLES (= NNCore.expectedCycles, the same for every vector),
-- STATUS right after START (BUSY, BUF, FILL) and at the end (DONE), ARGMAX,
-- DONE_COUNT, every OUTPUT. Three runs: the plain sequence, random idle
-- cycles between bus accesses, and an extra START while each vector runs
-- (must be ignored). A fourth run overlaps the vectors (START with OVERLAP):
-- vector k + 1 starts as soon as the inputs of k are read and k - 1 is
-- finished, the results of k - 2 are read after the START of k, and a START
-- with OVERLAP that comes too early must be ignored.
--
-- Not built by cabal (NNCore.hs and Net.hs are generated): `make golden-avalon`.
module Main (main) where

import Clash.Prelude (BitVector, Signed, simulate, unbundle, unpack)
import qualified Clash.Prelude as C
import Control.Monad (unless, when)
import Data.Bits (testBit)
import Data.List (sortOn)
import Numeric (readHex)
import System.Environment (getArgs)
import System.Exit (exitFailure)
import Text.Printf (printf)

import Blocks.Avalon (avalonOverhead, coreId)
import Blocks.Domain (Dom100)
import qualified NNCore
import qualified Net

-- | One bus cycle: (word address, read, write, writedata)
type BusIn = (BitVector 12, C.Bit, C.Bit, BitVector 32)

data Chk
  = Running Int | Ready Bool | Idle Int | Ident | Hash | Format | Cycles | Count Int | Argmax Int | Out Int Int
  | Features
  | Input Integer -- ^ an input read back: saturated to Net.valueBits

data Op = Wr Int Integer | Rd Int Chk | Nop

data Golden = Golden {gHash :: Integer, gOutputs :: Int, gVectors :: [([Integer], [Integer], Int)]}

parseGolden :: String -> Golden
parseGolden txt = Golden (hexVal "hash") (val "outputs") (vecs body)
  where
    ls = [words l | l <- lines txt, take 1 l /= "#"]
    val k = head [read v | [k', v] <- ls, k' == k]
    hexVal k = head [fst (head (readHex (drop 2 v))) | [k', v] <- ls, k' == k]
    body = [l | l@(t : _) <- ls, t `elem` ["in", "out"]]
    vecs (("in" : xs) : ("out" : ys) : rest) =
      let (outs, ["argmax", am]) = break (== "argmax") ys
       in (map read xs, map read outs, read am) : vecs rest
    vecs _ = []

toBus :: Op -> BusIn
toBus (Wr a d) = (fromIntegral a, 0, 1, fromInteger (d `mod` (2 ^ (32 :: Int))))
toBus (Rd a _) = (fromIntegral a, 1, 0, 0)
toBus Nop = (0, 0, 0, 0)

signed32 :: BitVector 32 -> Integer
signed32 bv = toInteger (unpack bv :: Signed 32)

-- | Two inputs as one packed write.
packPair :: (Integer, Integer) -> Integer
packPair (lo, hi) = (hi `mod` 65536) * 65536 + lo `mod` 65536

pairs :: [Integer] -> [(Integer, Integer)]
pairs (a : b : r) = (a, b) : pairs r
pairs [a] = [(a, 0)]
pairs [] = []

-- | INPUT_PACKED4: does the core have it (as 'Blocks.Avalon' decides), and the writes
-- of a vector that fits into 8 bits.
packed4 :: Golden -> Bool
packed4 g = Net.valueBits <= 8 && (if plane == 0 then 2 * pin >= 4 else plane `div` beats >= 2 && plane `mod` 4 == 0)
  where
    plane = C.natToNum @Net.InPlane :: Int
    beats = C.natToNum @Net.InBeats :: Int
    pin = (let (xs, _, _) = head (gVectors g) in length xs) `div` beats

writes4 :: [Integer] -> [Op]
writes4 xs = [Wr (0xE00 + k) (sum [(x `mod` 256) * 256 ^ j | (j, x) <- zip [0 :: Int ..] q]) | (k, q) <- zip [0 ..] (quads xs)]
  where
    quads [] = []
    quads l = take 4 l : quads (drop 4 l)

-- | Buffer used by vector k (the core starts with FILL = 0).
bufOf :: Int -> Int
bufOf k = (k - 1) `mod` 2

-- | Pseudo-random Bools with probability p of True (LCG, deterministic).
bools :: Int -> Double -> [Bool]
bools seed p = map (\x -> fromIntegral ((x `div` 65536) `mod` 1000) < p * 1000) (drop 1 (iterate lcg seed))
  where
    lcg x = (x * 1103515245 + 12345) `mod` 2147483648

expectedCycles :: Int
expectedCycles = NNCore.expectedCycles

-- | The bus sequence. gaps: idle cycles inserted after bus accesses (True =
-- one Nop); extraStart: a second START while each vector runs.
busOps :: Golden -> Int -> [Bool] -> Bool -> [Op]
busOps g n gaps extraStart =
  withGaps (replicate 4 Nop ++ writes 1) ++ concatMap segment [1 .. n] ++ results n ++ [Rd 0x2 (Idle n), Nop, Nop]
    -- inputs beyond the value width, read back while idle: saturated
    ++ [Wr (0x400 + i) x | (i, x) <- zip [0 ..] probes] ++ [Nop]
    ++ [Rd (0x400 + i) (Input (max minV (min maxV x))) | (i, x) <- zip [0 ..] probes] ++ [Nop]
  where
    vec k = gVectors g !! (k - 1)
    -- a gate network (no multipliers) takes pixels
    (minV, maxV) = if Net.maxMacs == 0 then (0, 255) else (negate (2 ^ (Net.valueBits - 1)), 2 ^ (Net.valueBits - 1) - 1)
    -- (resize keeps the sign bit of a Signed: +-300 tell saturation from it, +-2^15 do not)
    probes = [32767, -32768, 300, -300]
    writes k
      | k > n = []
      | packed4 g && k `mod` 3 == 0 = writes4 xs
      | odd k = [Wr (0xC00 + j) (packPair p) | (j, p) <- zip [0 ..] (pairs xs)]
      | otherwise = [Wr (0x400 + i) x | (i, x) <- zip [0 ..] xs]
      where (xs, _, _) = vec k
    results k =
      [Rd 0x0 Ident, Rd 0x3 Hash, Rd 0x6 Format, Rd 0xB Features, Rd 0x7 Cycles, Rd (0x8 + bufOf k) (Argmax k), Rd 0xA (Count k)]
        ++ [Rd (0x800 + 0x200 * bufOf k + o) (Out k o) | o <- [0 .. gOutputs g - 1]]
    startOf k = [Wr 0x1 1, Nop, Rd 0x2 (Running k)] ++ [Wr 0x1 1 | extraStart]
    -- Segment k: START k, then (while k computes) read the results of k-1 and
    -- write vector k+1, then wait until k is surely done.
    segment k =
      let busy = startOf k ++ withGaps ((if k > 1 then results (k - 1) else []) ++ writes (k + 1))
       in busy ++ replicate (expectedCycles + 8 - length busy) Nop
    withGaps ops = concat [op : [Nop | gap] | (op, gap) <- zip ops (cycle gaps)]

-- | The bus sequence with overlapping runs, one vector per @period@ cycles (or
-- as many as the writes take).
overlapOps :: Golden -> Int -> Int -> [Op]
overlapOps g n period =
  replicate 4 Nop ++ writes 1 ++ concatMap segment [1 .. n] ++ replicate (expectedCycles + 8) Nop
    ++ results (n - 1) ++ results n ++ [Rd 0xA (Count n), Rd 0x2 (Idle n), Nop, Nop]
  where
    vec k = gVectors g !! (k - 1)
    writes k
      | k > n = []
      | packed4 g = let (xs, _, _) = vec k in writes4 xs
      | otherwise = let (xs, _, _) = vec k in [Wr (0xC00 + j) (packPair p) | (j, p) <- zip [0 ..] (pairs xs)]
    results k
      | k < 1 = []
      | otherwise = Rd (0x8 + bufOf k) (Argmax k) : [Rd (0x800 + 0x200 * bufOf k + o) (Out k o) | o <- [0 .. gOutputs g - 1]]
    segment k =
      let busy = [Wr 0x1 3, Wr 0x1 3, Rd 0x2 (Running k), Rd 0x2 (Ready False)] ++ results (k - 2) ++ writes (k + 1)
       in busy ++ replicate (period - 2 - length busy) Nop ++ [Rd 0x2 (Ready True), Nop]

-- | Errors as (vector, message); vector 0 = not vector-specific.
check :: Golden -> (Chk, BitVector 32) -> [(Int, String)]
check g (c, v) = case c of
  Running k ->
    [ (k, printf "STATUS after START 0x%x: want BUSY, BUF=%d, FILL=%d" iv (bufOf k) (1 - bufOf k))
    | not (testBit v 0) || bit 2 /= bufOf k || bit 3 /= 1 - bufOf k ]
  Ready e -> [(0, printf "STATUS 0x%x: want READY = %s" iv (show e)) | testBit v 4 /= e]
  Idle k -> [(k, printf "final STATUS 0x%x: want DONE, not BUSY" iv) | testBit v 0 || not (testBit v 1)]
  Ident -> [(0, printf "ID 0x%08x" iv) | iv /= toInteger coreId]
  Hash -> [(0, printf "HASH 0x%08x /= 0x%08x" iv (gHash g)) | iv /= gHash g]
  Format -> [(0, printf "FORMAT 0x%08x /= 0x%08x" iv format) | iv /= format]
  Features -> [(0, printf "FEATURES 0x%08x" iv) | iv /= (if packed4 g then 1 else 0) + (if Net.maxMacs == 0 then 2 else 0)]
  Cycles -> [(0, printf "CYCLES %d /= %d" iv expectedCycles) | iv /= toInteger expectedCycles]
  Input e -> [(0, printf "INPUT read back %d /= %d" (signed32 v) e) | signed32 v /= e]
  Count k -> [(k, printf "DONE_COUNT %d /= %d" iv k) | iv /= toInteger k]
  Argmax k -> let (_, _, am) = gVectors g !! (k - 1) in [(k, printf "ARGMAX %d /= %d" iv am) | iv /= toInteger am]
  Out k o ->
    let (_, os, _) = gVectors g !! (k - 1)
        e = os !! o
     in [(k, printf "OUTPUT[%d] %d /= %d" o (signed32 v) e) | signed32 v /= e]
  where
    iv = toInteger v
    bit i = if testBit v i then 1 else 0 :: Int
    -- [7:0] frac, [15:8] value bits, [23:16] layers, [31:24] lanes (docs/formats.md, section 5)
    format = toInteger (Net.fracBits + Net.valueBits * 256 + Net.layerCount * 65536 + min 255 Net.maxMacs * 16777216)

-- | One run: the number of failed vectors (and whether a general check failed).
run :: Golden -> Int -> String -> [Op] -> IO Bool
run g n name ops = do
  let outs = simulate @Dom100 (\s -> let (a, r, w, d) = unbundle s in NNCore.core a r w d) (map toBus ops)
      -- readdata belongs to the read issued one cycle earlier
      responses = [(c, v) | (Rd _ c, v) <- zip ops (drop 1 outs ++ [0])]
      errs = concatMap (check g) responses
      failedVecs = [k | (k, _) <- errs]
      bad = length (filter (`elem` failedVecs) [1 .. n])
  mapM_ (\(k, e) -> printf "  vector %d: %s\n" k e) (take 10 (sortOn fst errs))
  printf "%-16s %d/%d vectors bit-exact over the bus, %d bus cycles\n" name (n - bad) n (length ops)
  pure (bad == 0 && 0 `notElem` failedVecs)

main :: IO ()
main = do
  args <- getArgs
  (path, limit) <- case args of
    [p] -> pure (p, Nothing)
    [p, k] -> pure (p, Just (read k))
    _ -> putStrLn "usage: golden-avalon GOLDEN.txt [VECTORS]" >> exitFailure
  g <- parseGolden <$> readFile path
  unless (gHash g == Net.netHash) $ do
    printf "%s: network 0x%x, the generated Net.hs is 0x%x\n" path (gHash g) Net.netHash
    exitFailure
  unless (NNCore.cyclesMeasured || NNCore.expectedCycles == Net.latencyCycles + avalonOverhead) $ do
    printf "NNCore.expectedCycles %d /= Net.latencyCycles %d + avalonOverhead %d (Gen.Clash.avalonOverheadCycles is stale)\n"
      NNCore.expectedCycles Net.latencyCycles avalonOverhead
    exitFailure
  let n = maybe (length (gVectors g)) (min (length (gVectors g))) limit
  printf "%s: %d vectors, expected CYCLES %d (latency %d + %d)\n" path n expectedCycles Net.latencyCycles avalonOverhead
  -- START k + 1 needs the inputs of k read and k - 1 finished
  let period = max (Net.throughputCycles + 4) ((expectedCycles + 1) `div` 2 + 4)
  oks <- sequence
    [ run g n "plain" (busOps g n [False] False)
    , run g n "bus gaps" (busOps g n (bools 5 0.3) False)
    , run g n "START while busy" (busOps g n [False] True)
    , run g n "overlapping" (overlapOps g n period)
    ]
  when (and oks) (putStrLn "PASS")
  unless (and oks) (putStrLn "FAIL" >> exitFailure)
