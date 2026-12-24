-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise -fplugin GHC.TypeLits.KnownNat.Solver #-}

-- | Simulation tests of the blocks: stream handshake (skid, chains) under
-- random stalls on both sides, the fixed-point helpers against the integer
-- formulas of docs/formats.md (as Gen.Quant), the folded dense layer against the
-- same formulas with random weights, and the CNN blocks (window, max pooling,
-- collect, convolution = window |> dense, a small CNN) and the grouped layer
-- (random gather tables, a depthwise convolution, a fixed basis from vecRom and from groupedFixed) against list references of
-- the same integer formulas.
module Main (main) where

import Clash.Prelude (KnownNat, Signed, Vec (..), bitCoerce, natToNum, resize, type (*), type (+), type (<=))
import qualified Clash.Prelude as C
import qualified Clash.Sized.Vector as V
import Data.List (findIndices)
import Data.Maybe (fromJust)
import Control.Monad (unless)
import Data.Bits (shiftL, shiftR)
import Data.IORef
import System.Exit (exitFailure)
import Text.Printf (printf)

import Blocks.Act
import Blocks.Dense
import Blocks.Domain (Dom100)
import Blocks.Fixed
import Blocks.Grouped
import Blocks.Rom (listRom, vecRom)
import Blocks.Sim
import Blocks.Stream
import Blocks.Wide
import Blocks.Window

-- ---------------------------------------------------------------------------
-- Tiny test harness

type Check = (String, Bool)

-- | Pseudo-random Bools with probability p of True (LCG, deterministic).
bools :: Int -> Double -> [Bool]
bools seed p = map (\x -> fromIntegral ((x `div` 65536) `mod` 1000) < p * 1000) (drop 1 (iterate lcg seed))
  where
    lcg x = (x * 1103515245 + 12345) `mod` 2147483648

-- | (idle probability, ready probability) of the stall scenarios.
scenarios :: [(Int, Double, Double)]
scenarios = [(s, pIdle, pRdy) | (s, (pIdle, pRdy)) <- zip [1 ..] combos]
  where
    combos = [(0, 1), (0.5, 1), (0, 0.5), (0.3, 0.7), (0.7, 0.3), (0.5, 0.5), (0.9, 0.9)]

-- ---------------------------------------------------------------------------
-- Stream tests

type V4 = Vec 4 Value

inputs :: [V4]
inputs = [C.map (\k -> fromIntegral (i * 37 + fromIntegral k * 1001 - 20000)) C.indicesI | i <- [0 .. 199 :: Int]]

-- | Run a block with a stall scenario and check order, completeness, and the
-- hold rule on its output.
streamChecks
  :: String -> (C.HiddenClockResetEnable Dom100 => Block Dom100 V4 V4) -> (V4 -> V4) -> [Check]
streamChecks name blk ref = concat
  [ [ (printf "%s, stalls %d: all beats in order" name s, transferred t == map ref inputs)
    , (printf "%s, stalls %d: hold rule" name s, null (holdViolations t))
    ]
  | (s, pIdle, pRdy) <- scenarios
  , let t = runBlock blk (bools (s * 7) pIdle) (bools (s * 13 + 1) pRdy) 3000 inputs
  ]

-- | Without stalls a skid has latency 1 and passes one beat per cycle.
throughputChecks :: [Check]
throughputChecks =
  [ ("skid: first beat one cycle after the source", firstOut == Just 3)
  , ("skid: one beat per cycle", length (transferred t) == length inputs)
  ]
  where
    n = 3 + length inputs
    t = runBlock (skid :: Block Dom100 V4 V4) [False] [True] n inputs
    firstOut = lookup True [(maybe False (const True) d, k) | (k, (d, _)) <- zip [0 :: Int ..] t]

-- ---------------------------------------------------------------------------
-- Fixed-point tests (reference: the formulas of docs/formats.md, on Int)

sat16 :: Int -> Int
sat16 = max (-32768) . min 32767

refDot :: Int -> Int -> [Int] -> [Int] -> Int
refDot f b ws xs = sat16 (((b `shiftL` f) + sum (zipWith (*) ws xs)) `shiftR` f)

dot :: Value -> [Value] -> [Value] -> Value
dot b ws xs = rescale @8 (foldl (\a (w, x) -> mulAcc a x w) (biasAcc @8 b) (zip ws xs) :: Acc)

edges :: [Int]
edges = [-32768, -32767, -257, -256, -255, -9, -8, -7, -1, 0, 1, 7, 8, 255, 256, 32766, 32767]

-- | lutAct reads entry (clamp (x, -8, 8) + 8) * 64 of its table (fixfold
-- Gen.Quant.actIndex), for every 16-bit input. The table here is the identity
-- on indices, so the output is the index read.
lutChecks :: [Check]
lutChecks =
  [ (printf "lutAct %d: index of every input" f, and [toI (look f (v x)) == refIdx f x | x <- [-32768 .. 32767]])
  | f <- [4, 8, 12 :: Int] ]
  where
    v = fromIntegral :: Int -> Value
    toI = fromIntegral :: Value -> Int
    tbl = C.iterateI (+ 1) 0 :: Vec 1024 Value
    look :: Int -> Value -> Value
    look 4 = lutAct @4 tbl
    look 8 = lutAct @8 tbl
    look _ = lutAct @12 tbl
    refIdx f x =
      let one = 2 ^ f
          off = max 0 (min (16 * one - 1) (x + 8 * one))
       in if f >= 6 then off `shiftR` (f - 6) else off `shiftL` (6 - f)

fixedChecks :: [Check]
fixedChecks =
  [ ("relu", and [toI (relu (v x)) == max 0 x | x <- edges])
  , ("leakyRelu 3 (floor)", and [toI (leakyRelu @3 (v x)) == (if x < 0 then x `shiftR` 3 else x) | x <- edges])
  , ("rescale 8 saturates and floors",
      and [toI (rescale @8 (fromIntegral a :: Acc)) == sat16 (a `shiftR` 8)
          | a <- [minBound', -8388609, -8388608, -257, -256, -1, 0, 255, 256, 8388607, 8388608, maxBound']])
  , ("dense dot products (bias, sums, saturation)",
      and [ toI (dot (v b) (map v ws) (map v xs)) == refDot 8 b ws xs
          | (b, ws, xs) <- dots ])
  ]
  where
    v = fromIntegral :: Int -> Value
    toI = fromIntegral :: Value -> Int
    minBound' = -(2 ^ (47 :: Int)) :: Int
    maxBound' = 2 ^ (47 :: Int) - 1 :: Int
    dots =
      [ (b, ws, xs)
      | (b, k) <- zip edges [1 :: Int ..]
      , let ws = take 784 [((i * 7919 + k * 31) `mod` 65536) - 32768 | i <- [1 ..]]
            xs = take 784 [((i * 104729 + k) `mod` 2048) - 1024 | i <- [1 ..]]
      ]
      ++ [(0, replicate 784 32767, replicate 784 32767), (0, replicate 784 (-32768), replicate 784 32767)]

-- ---------------------------------------------------------------------------
-- Dense layer tests

-- | Pseudo-random Ints in [lo, hi].
ints :: Int -> Int -> Int -> [Int]
ints seed lo hi = map (\x -> lo + (x `div` 65536) `mod` (hi - lo + 1)) (drop 1 (iterate lcg seed))
  where
    lcg x = (x * 1103515245 + 12345) `mod` 2147483648

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = take n xs : chunks n (drop n xs)

vec :: KnownNat n => [a] -> Vec n a
vec = fromJust . V.fromList

-- | A dense layer with random weights (nIn = ni * q * s, nOut = nf * pe, s
-- inputs per cycle) on a few random input vectors, against the reference
-- formula, under every stall scenario; plus, without stalls, the cycles per
-- vector.
denseChecks, denseShiftChecks
  :: forall ni q s nf pe.
     ( KnownNat ni, KnownNat q, KnownNat s, KnownNat nf, KnownNat pe, 1 <= ni, 1 <= q, 1 <= s, 1 <= nf, 1 <= pe
     , KnownNat (Depth ni q), 1 <= Depth ni q )
  => Int -> [Check]
denseChecks = denseChecksWith @ni @q @s @nf @pe False
-- | 'denseShiftB' (16 bit, codes of 5 bits) with random weights of two terms 0 or +-2^j.
denseShiftChecks = denseChecksWith @ni @q @s @nf @pe True

denseChecksWith
  :: forall ni q s nf pe.
     ( KnownNat ni, KnownNat q, KnownNat s, KnownNat nf, KnownNat pe, 1 <= ni, 1 <= q, 1 <= s, 1 <= nf, 1 <= pe
     , KnownNat (Depth ni q), 1 <= Depth ni q )
  => Bool -> Int -> [Check]
denseChecksWith shifts seed =
  [ (printf "%s, stalls %d: outputs bit-exact" name s, outputs t == ref)
  | (s, pIdle, pRdy) <- scenarios
  , let t = run (bools (s * 7 + seed) pIdle) (bools (s * 13 + seed) pRdy) (40 * perVec * nVec + 200)
  ]
  ++ [ (printf "%s: no stalls, %d cycles per vector" name perVec, gaps == replicate (nVec - 1) perVec)
     , (printf "%s: hold rule" name, null (holdViolations t0)) ]
  where
    simd = natToNum @s :: Int
    pin = natToNum @q * simd
    nIn = natToNum @ni * pin
    nOut = natToNum @nf * natToNum @pe
    pe = natToNum @pe :: Int
    nVec = 6
    name = printf "%s %dx%d (pin %d, pe %d, s %d)" (if shifts then "denseShiftB" else "dense" :: String) nIn nOut pin pe simd :: String
    perVec = max (natToNum @nf * (nIn `div` simd)) (natToNum @ni) -- groups back to back; loading overlaps

    -- W[o][i] and b[o]: mostly moderate, some large enough to saturate
    big = seed `mod` 2 == 0
    w | shifts = map (map (\(a, c) -> term a + term c)) codes
      | otherwise = chunks nIn (take (nOut * nIn) (ints seed (if big then -32768 else -2048) (if big then 32767 else 2047)))
    -- shift codes of two terms (0, +-2^0 .. +-2^14, -2^15), at least one of them small enough for a 16-bit sum
    codes = chunks nIn (take (nOut * nIn) (zip (ints (seed + 3) (if big then -15 else -9) (if big then 14 else 9)) (ints (seed + 4) (-14) 14)))
    term a = signum a * 2 ^ max 0 (abs a - 1) :: Int
    codeWords =
      [ vec [ let (a, c') = codes !! (g * pe + k) !! (c * simd + j) in bitCoerce (fromIntegral a :: Signed 5, fromIntegral c' :: Signed 5)
            | k <- [0 .. pe - 1], j <- [0 .. simd - 1] ]
      | g <- [0 .. natToNum @nf - 1], c <- [0 .. nIn `div` simd - 1] ] :: [Vec (pe * s) (Signed 10)]
    b = take nOut (ints (seed + 1) (-32768) 32767)
    xs = chunks nIn (take (nVec * nIn) (ints (seed + 2) (-4096) 4095))
    ref = [[refDot 8 (b !! o) (w !! o) x | o <- [0 .. nOut - 1]] | x <- xs]

    -- ROM words: weights g * nIn/s + c -> W[g*pe + k][c*s + j] (k-major); biases g -> b[g*pe + k]
    wWords =
      [ vec [fromIntegral (w !! (g * pe + k) !! (c * simd + j)) | k <- [0 .. pe - 1], j <- [0 .. simd - 1]]
      | g <- [0 .. natToNum @nf - 1], c <- [0 .. nIn `div` simd - 1] ]
    bWords = [vec [fromIntegral (b !! (g * pe + k)) | k <- [0 .. pe - 1]] | g <- [0 .. natToNum @nf - 1]]
    beats = map (vec . map fromIntegral) (concatMap (chunks pin) xs) :: [Vec (q * s) Value]

    run idle ready n
      | shifts = runBlock @Dom100 (denseShiftB @5 @8 @16 @16 @ni @q @s @nf @pe (listRom codeWords) (listRom bWords)) idle ready n beats
      | otherwise = runBlock @Dom100 (dense @8 @ni @q @s @nf @pe (listRom wWords) (listRom bWords)) idle ready n beats
    outputs t = chunks nOut (map (fromIntegral :: Value -> Int) (concatMap C.toList (transferred t)))

    t0 = run [False] [True] (perVec * nVec + 50)
    lastBeats = [k | (k, j) <- zip (findIndices isTransfer t0) [1 :: Int ..], j `mod` natToNum @nf == 0]
    isTransfer (d, r) = r && maybe False (const True) d
    gaps = zipWith (-) (drop 1 lastBeats) lastBeats

-- | The accumulator's width ('AccOf') at its limit: 8 bits, f = 8, every input and weight
-- -128 with the largest bias, and inputs -128, weights 127 with the smallest.
accChecks :: [Check]
accChecks =
  [ (printf "denseB 8 bit, f 8, 6 inputs: weights %d, bias %d at the accumulator's limit" w b, out w b == [refDot 8 b (replicate 6 w) (replicate 6 (-128))])
  | (w, b) <- [(-128, 127), (127, -128)] ]
  where
    out :: Int -> Int -> [Int]
    out w b = map (fromIntegral :: Value -> Int) (concatMap C.toList (transferred (runBlock @Dom100 (blk w b) [False] [True] 60 beats)))
    blk w b = denseB @8 @8 @16 @2 @1 @3 @1 @1 (listRom (replicate 2 (C.repeat (fromIntegral w)))) (listRom [C.repeat (fromIntegral b)])
    beats = replicate 2 (C.repeat (-128)) :: [Vec 3 (Signed 8)]

-- | 'shift2' in 8 bits (codes of 4 bits): every pair of codes whose weight fits 8 bits,
-- times every input, against the product.
shift2Checks :: [Check]
shift2Checks =
  [ ( "shift2, 8 bit: all inputs, all pairs of terms"
    , and [ sumShift2 (shift2 @4 x (bitCoerce (a, c)) :> Nil) == (resize (mulProd x (fromIntegral w)) :: Signed 16)
          | a <- [minBound .. maxBound :: Signed 4], c <- [minBound .. maxBound :: Signed 4]
          , let w = term a + term c, w >= -128, w < 128, x <- [minBound .. maxBound :: Signed 8] ] ) ]
  where term k = let m = abs (toInteger k) in if m == 0 then 0 else signum (toInteger k) * 2 ^ (m - 1)

-- ---------------------------------------------------------------------------
-- CNN blocks
--
-- Images are lists of pixels in raster order, a pixel a list of c channels.

refWindow :: Int -> Int -> Int -> [[Int]] -> [[Int]]
refWindow k h w img =
  [concat [img !! ((y + i) * w + x + j) | i <- [0 .. k - 1], j <- [0 .. k - 1]] | y <- [0 .. h - k], x <- [0 .. w - k]]

refPool :: Int -> Int -> Int -> [[Int]] -> [[Int]]
refPool k h w img =
  [ foldr1 (zipWith max) [img !! ((y * k + i) * w + x * k + j) | i <- [0 .. k - 1], j <- [0 .. k - 1]]
  | y <- [0 .. h `div` k - 1], x <- [0 .. w `div` k - 1] ]

-- | Convolution as dense on every window: weights in window order
-- (W[o][(i*k + j)*c + ch]), then the activation.
refConv :: Int -> Int -> Int -> [[Int]] -> [Int] -> (Int -> Int) -> [[Int]] -> [[Int]]
refConv k h w wt b act img = [[act (refDot 8 bo wo win) | (wo, bo) <- zip wt b] | win <- refWindow k h w img]

images :: Int -> Int -> Int -> Int -> Int -> Int -> [[[Int]]]
images seed n h w c range = chunks (h * w) (chunks c (take (n * h * w * c) (ints seed (-range) (range - 1))))

toBeats :: KnownNat c => [[[Int]]] -> [Vec c Value]
toBeats = map (vec . map fromIntegral) . concat

fromBeats :: [Vec n Value] -> [[Int]]
fromBeats = map (map (fromIntegral :: Value -> Int) . C.toList)

-- | A block on image streams against a reference, under every stall
-- scenario, plus the hold rule and (without stalls) all outputs within a
-- cycle budget (the throughput of the slowest block, plus latency).
imageChecks
  :: forall a b. (KnownNat a, KnownNat b)
  => String -> (C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec a Value) (Vec b Value))
  -> [[[Int]]] -> [[Int]] -> Int -> [Check]
imageChecks name blk imgs ref budget =
  [ (printf "%s, stalls %d: outputs bit-exact" name s, fromBeats (transferred t) == ref)
  | (s, pIdle, pRdy) <- scenarios
  , let t = runBlock blk (bools (s * 7 + 3) pIdle) (bools (s * 13 + 5) pRdy) (40 * pixels + 200) (toBeats imgs)
  ]
  ++ [ (printf "%s: hold rule" name, null (holdViolations t0))
     , (printf "%s: no stalls, done within %d cycles" name budget, fromBeats (transferred t0) == ref) ]
  where
    pixels = sum (map length imgs)
    t0 = runBlock blk [False] [True] budget (toBeats imgs)

windowChecks
  :: forall k h w c. (KnownNat k, KnownNat h, KnownNat w, KnownNat c, 1 <= k, 1 <= h, 1 <= w, k <= h, k <= w)
  => Int -> [Check]
windowChecks seed = imageChecks (printf "window %d on %dx%dx%d" k h w c) (slidingWindow @k @h @w @c) imgs ref (3 * h * w + 4)
  where
    (k, h, w, c) = (natToNum @k, natToNum @h, natToNum @w, natToNum @c) :: (Int, Int, Int, Int)
    imgs = images seed 3 h w c 32768
    ref = concatMap (refWindow k h w) imgs

-- | Zero padding p on every side of an h x w image.
refPad :: Int -> Int -> Int -> Int -> [[Int]] -> [[Int]]
refPad p c h w img =
  [ if y >= p && y < p + h && x >= p && x < p + w then img !! ((y - p) * w + x - p) else replicate c 0
  | y <- [0 .. h + 2 * p - 1], x <- [0 .. w + 2 * p - 1] ]

padChecks
  :: forall p h w c. (KnownNat p, KnownNat h, KnownNat w, KnownNat c, 1 <= h, 1 <= w)
  => Int -> [Check]
padChecks seed = imageChecks (printf "pad %d on %dx%dx%d" p h w c) (pad @p @h @w @c) imgs ref (3 * (h + 2 * p) * (w + 2 * p) + 4)
  where
    (p, h, w, c) = (natToNum @p, natToNum @h, natToNum @w, natToNum @c) :: (Int, Int, Int, Int)
    imgs = images seed 3 h w c 32768
    ref = concatMap (refPad p c h w) imgs

-- | A padded convolution's windows: pad |> slidingWindow on the larger image.
padWindowChecks
  :: forall k p h w c. (KnownNat k, KnownNat p, KnownNat h, KnownNat w, KnownNat c, 1 <= k, 1 <= h, 1 <= w, k <= h + 2 * p, k <= w + 2 * p)
  => Int -> [Check]
padWindowChecks seed =
  imageChecks (printf "pad %d |> window %d on %dx%dx%d" p k h w c) (pad @p @h @w @c |> slidingWindow @k @(h + 2 * p) @(w + 2 * p) @c)
    imgs ref (3 * (h + 2 * p) * (w + 2 * p) + 6)
  where
    (k, p, h, w, c) = (natToNum @k, natToNum @p, natToNum @h, natToNum @w, natToNum @c) :: (Int, Int, Int, Int, Int)
    imgs = images seed 3 h w c 32768
    ref = concatMap (refWindow k (h + 2 * p) (w + 2 * p) . refPad p c h w) imgs

-- | 'slidingWindowCrop': only the top-left ho x wo windows (the rest of the
-- image is consumed); in the cycle budget: one pixel per cycle.
windowCropChecks
  :: forall k h w c ho wo.
     ( KnownNat k, KnownNat h, KnownNat w, KnownNat c, KnownNat ho, KnownNat wo
     , 1 <= k, 1 <= h, 1 <= w, k <= h, k <= w, 1 <= ho, 1 <= wo, ho + k <= h + 1, wo + k <= w + 1 )
  => Int -> [Check]
windowCropChecks seed =
  imageChecks (printf "window %d on %dx%dx%d, crop %dx%d" k h w c ho wo) (slidingWindowCrop @k @h @w @c @ho @wo) imgs ref (3 * h * w + 4)
  where
    (k, h, w, c) = (natToNum @k, natToNum @h, natToNum @w, natToNum @c) :: (Int, Int, Int, Int)
    (ho, wo) = (natToNum @ho, natToNum @wo) :: (Int, Int)
    imgs = images seed 3 h w c 32768
    ref = concat [[win | (n, win) <- zip [0 :: Int ..] (refWindow k h w img), n `div` (w - k + 1) < ho, n `mod` (w - k + 1) < wo] | img <- imgs]

poolChecks
  :: forall k h w c. (KnownNat k, KnownNat h, KnownNat w, KnownNat c, 1 <= k, 1 <= h, 1 <= w, k <= h, k <= w)
  => Int -> [Check]
poolChecks seed = imageChecks (printf "maxPool %d on %dx%dx%d" k h w c) (maxPool @k @h @w @c) imgs ref (3 * h * w + 4)
  where
    (k, h, w, c) = (natToNum @k, natToNum @h, natToNum @w, natToNum @c) :: (Int, Int, Int, Int)
    imgs = images seed 3 h w c 32768
    ref = concatMap (refPool k h w) imgs

collectChecks :: [Check]
collectChecks =
  [ (printf "collect 3 x 2, stalls %d: all beats in order" s, fromBeats (transferred t) == chunks 6 (concat xs))
  | (s, pIdle, pRdy) <- scenarios
  , let t = runBlock @Dom100 (collect @3 @2) (bools (s * 7) pIdle) (bools (s * 13 + 1) pRdy) 2000 (map (vec . map fromIntegral) xs :: [Vec 2 Value])
  ]
  where
    xs = chunks 2 (take (2 * 3 * 50) (ints 77 (-32768) 32767))

-- | ROM words of a folded dense layer (as in 'denseChecks'): weights g * nIn/s
-- + c -> W[g*pe + k][c*s + j] (k-major), biases g -> b[g*pe + k].
romsFor :: forall s nf pe. (KnownNat s, KnownNat nf, KnownNat pe) => [[Int]] -> [Int] -> ([Vec (pe * s) Value], [Vec pe Value])
romsFor w b = (wWords, bWords)
  where
    (simd, pe) = (natToNum @s, natToNum @pe) :: (Int, Int)
    nIn = case w of r : _ -> length r; [] -> 0
    wWords =
      [ vec [fromIntegral (w !! (g * pe + k) !! (c * simd + j)) | k <- [0 .. pe - 1], j <- [0 .. simd - 1]]
      | g <- [0 .. natToNum @nf - 1], c <- [0 .. nIn `div` simd - 1] ]
    bWords = [vec [fromIntegral (b !! (g * pe + k)) | k <- [0 .. pe - 1]] | g <- [0 .. natToNum @nf - 1]]

weights :: Int -> Int -> Int -> Int -> ([[Int]], [Int])
weights seed nOut nIn range = (chunks nIn (take (nOut * nIn) (ints seed (-range) (range - 1))), take nOut (ints (seed + 1) (-32768) 32767))

-- | Convolution k 3 on a 7x6 image of 2 channels -> 4 channels, ReLU:
-- window |> dense (18 inputs as 6 slices of 3, 4 outputs in 2 groups of 2)
-- |> relu |> collect. The dense layer takes 2 * (18/3 + 5) = 22 cycles per
-- window, 20 windows per image.
convChecks :: Int -> [Check]
convChecks seed = imageChecks "conv 3x3, 7x6x2 -> 4 (dense pe 2 x 2 groups, simd 3)" blk imgs ref (3 * 20 * 22 + 60)
  where
    (wt, b) = weights seed 4 18 (if even seed then 32768 else 2048)
    (wW, bW) = romsFor @3 @2 @2 wt b
    imgs = images (seed + 2) 3 7 6 2 4096
    ref = concatMap (refConv 3 7 6 wt b (max 0)) imgs
    blk :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 2 Value) (Vec 4 Value)
    blk = slidingWindow @3 @7 @6 @2 |> dense @8 @1 @6 @3 @2 @2 (listRom wW) (listRom bW) |> actS relu |> collect @2 @2

-- ---------------------------------------------------------------------------
-- Grouped layer (Blocks.Grouped)

-- | 'grouped' with a random gather table and random weights (n inputs per
-- beat; nf groups of pe outputs, each of t * s products) on a few random beats,
-- against the reference formula, under every stall scenario; plus, without
-- stalls, nf * t cycles per beat.
groupedChecks
  :: forall n nf pe t s.
     ( KnownNat n, KnownNat nf, KnownNat pe, KnownNat t, KnownNat s
     , 1 <= n, 1 <= nf, 1 <= pe, 1 <= t, 1 <= s, KnownNat (GDepth t), 1 <= GDepth t )
  => Int -> [Check]
groupedChecks = groupedChecksWith @n @nf @pe @t @s False

-- | 'groupedFixed' as 'groupedChecks', with random weights 0 or +-2^j (j up to
-- 15: -2^15 included) as shift codes.
groupedFixedChecks
  :: forall n nf pe t s.
     ( KnownNat n, KnownNat nf, KnownNat pe, KnownNat t, KnownNat s
     , 1 <= n, 1 <= nf, 1 <= pe, 1 <= t, 1 <= s, KnownNat (GDepth t), 1 <= GDepth t )
  => Int -> [Check]
groupedFixedChecks = groupedChecksWith @n @nf @pe @t @s True

groupedChecksWith
  :: forall n nf pe t s.
     ( KnownNat n, KnownNat nf, KnownNat pe, KnownNat t, KnownNat s
     , 1 <= n, 1 <= nf, 1 <= pe, 1 <= t, 1 <= s, KnownNat (GDepth t), 1 <= GDepth t )
  => Bool -> Int -> [Check]
groupedChecksWith fixed seed =
  [ (printf "%s, stalls %d: outputs bit-exact" name sc, outputs tr == ref)
  | (sc, pIdle, pRdy) <- scenarios
  , let tr = run (bools (sc * 7 + seed) pIdle) (bools (sc * 13 + seed) pRdy) (40 * perBeat * nBeat + 200)
  ]
  ++ [ (printf "%s: no stalls, %d cycles per beat" name perBeat, gaps == replicate (nBeat - 1) perBeat)
     , (printf "%s: hold rule" name, null (holdViolations t0)) ]
  where
    (n, nf, pe, t, s) = (natToNum @n, natToNum @nf, natToNum @pe, natToNum @t, natToNum @s) :: (Int, Int, Int, Int, Int)
    nOut = nf * pe
    nBeat = 6
    perBeat = nf * t
    name = printf "%s %d -> %d (pe %d, t %d, s %d)" (if fixed then "groupedFixed" else "grouped" :: String) n nOut pe t s :: String
    big = even seed
    -- word g * t + r, position k * s + j: an input index and a weight
    idx = chunks (pe * s) (take (nf * t * pe * s) (ints seed 0 (n - 1)))
    wts = chunks (pe * s) (take (nf * t * pe * s) (if fixed then map pow2 (ints (seed + 1) (-16) 15)
                                                   else ints (seed + 1) (if big then -32768 else -2048) (if big then 32767 else 2047)))
    -- -16 .. 15 -> -2^15 .. -1, 0, 1 .. 2^14 (and 0 again for 15, so zeros are frequent)
    pow2 v | v < 0 = negate (2 ^ (negate v - 1))
           | v == 0 || v == 15 = 0
           | otherwise = 2 ^ (v - 1)
    b = take nOut (ints (seed + 2) (-32768) 32767)
    xs = chunks n (take (nBeat * n) (ints (seed + 3) (-4096) 4095))
    ref =
      [ [ refGather (b !! (g * pe + k)) [(wts !! (g * t + r') !! (k * s + j), x !! (idx !! (g * t + r') !! (k * s + j))) | r' <- [0 .. t - 1], j <- [0 .. s - 1]]
        | g <- [0 .. nf - 1], k <- [0 .. pe - 1] ]
      | x <- xs ]
    refGather bo ps = sat16 (((bo `shiftL` 8) + sum [w' * x' | (w', x') <- ps]) `shiftR` 8)

    table = vec (map (vec . map fromIntegral) idx) :: Vec (nf * t) (Vec (pe * s) (C.Index n))
    wWords = map (vec . map fromIntegral) wts :: [Vec (pe * s) Value]
    bWords = [vec [fromIntegral (b !! (g * pe + k)) | k <- [0 .. pe - 1]] | g <- [0 .. nf - 1]] :: [Vec pe Value]
    beats = map (vec . map fromIntegral) xs :: [Vec n Value]

    codes = vec [vec [maybe (error "not 0 or +-2^j") id (pow2Code (toInteger w')) | w' <- ws] | ws <- wts] :: Vec (nf * t) (Vec (pe * s) Pow2)
    blk :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec n Value) (Vec pe Value)
    blk | fixed = groupedFixed @8 @n @nf @pe @t @s table codes (listRom bWords)
        | otherwise = grouped @8 @n @nf @pe @t @s table (listRom wWords) (listRom bWords)
    run idle ready cyc = runBlock @Dom100 blk idle ready cyc beats
    outputs tr = chunks nOut (map (fromIntegral :: Value -> Int) (concatMap C.toList (transferred tr)))

    t0 = run [False] [True] (perBeat * nBeat + 50)
    lastBeats = [k | (k, j) <- zip (findIndices isTransfer t0) [1 :: Int ..], j `mod` nf == 0]
    isTransfer (d, r) = r && maybe False (const True) d
    gaps = zipWith (-) (drop 1 lastBeats) lastBeats

-- | Depthwise convolution 3x3 with channel multiplier 2 on a 6x5 image of 3
-- channels -> 6 channels, ReLU: window |> grouped |> relu |> collect. Output
-- o = 2 ch + m reads the 9 window inputs (i*3 + j)*3 + ch of its channel.
-- pe 3 (outputs 0..2, then 3..5), t 3 reads of s 3: 2 * 3 = 6 cycles per window.
depthwiseChecks :: Int -> [Check]
depthwiseChecks seed = imageChecks "depthwise 3x3 x2, 6x5x3 -> 6 (grouped pe 3 x 2 groups, t 3, s 3)" blk imgs ref (3 * 12 * 6 + 60)
  where
    (c, mult, k, pe, t, s) = (3, 2, 3, 3, 3, 3) :: (Int, Int, Int, Int, Int, Int)
    nOut = c * mult
    nf = nOut `div` pe
    (dw, b) = weights seed nOut (k * k) (if even seed then 32768 else 2048) -- dw[o][i*k + j]
    -- input index and weight of output o, product p (p = r * s + j: tap (i, j') = p divMod k)
    tap o p = ((p * c) + o `div` mult, dw !! o !! p)
    table = vec [vec [fromIntegral (fst (tap (g * pe + kk) (r * s + j))) | kk <- [0 .. pe - 1], j <- [0 .. s - 1]] | g <- [0 .. nf - 1], r <- [0 .. t - 1]]
    wW = [vec [fromIntegral (snd (tap (g * pe + kk) (r * s + j))) | kk <- [0 .. pe - 1], j <- [0 .. s - 1]] | g <- [0 .. nf - 1], r <- [0 .. t - 1]]
    bW = [vec [fromIntegral (b !! (g * pe + kk)) | kk <- [0 .. pe - 1]] | g <- [0 .. nf - 1]]
    -- the same as a dense convolution whose weights are zero outside the channel
    full = [[if ch == o `div` mult then dw !! o !! pos else 0 | pos <- [0 .. k * k - 1], ch <- [0 .. c - 1]] | o <- [0 .. nOut - 1]]
    imgs = images (seed + 2) 3 6 5 3 4096
    ref = concatMap (refConv 3 6 5 full b (max 0)) imgs
    blk :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 3 Value) (Vec 6 Value)
    blk = slidingWindow @3 @6 @5 @3 |> grouped @8 @27 @2 @3 @3 @3 table (listRom wW) (listRom bW) |> actS relu |> collect @2 @3

-- | A depthwise convolution with a fixed basis (ones, x and y gradient: weights
-- 0, +-1) from 'vecRom': all products in one read (one weight word, constants),
-- and in 3 groups of 3 reads (a table of 9 words).
basisChecks :: Int -> [Check]
basisChecks seed =
  imageChecks "fixed basis 3x3 x3, 6x5x3 -> 9 (vecRom, one word: pe 9, t 1, s 9)" blk1 imgs ref (3 * 30 + 60)
    ++ imageChecks "fixed basis 3x3 x3, 6x5x3 -> 9 (vecRom, 9 words: pe 3 x 3 groups, t 3, s 3)" blk3 imgs ref (3 * 12 * 9 + 60)
    ++ imageChecks "fixed basis 3x3 x3, 6x5x3 -> 9 (groupedFixed, one word: pe 9, t 1, s 9)" fix1 imgs ref (3 * 30 + 60)
    ++ imageChecks "fixed basis 3x3 x3, 6x5x3 -> 9 (groupedFixed, 9 words: pe 3 x 3 groups, t 3, s 3)" fix3 imgs ref (3 * 12 * 9 + 60)
  where
    (c, mult, k) = (3, 3, 3) :: (Int, Int, Int)
    nOut = c * mult
    basis = [[1, 1, 1, 1, 1, 1, 1, 1, 1], [-1, 0, 1, -1, 0, 1, -1, 0, 1], [-1, -1, -1, 0, 0, 0, 1, 1, 1]]
    dw = [map (* 256) (basis !! (o `mod` mult)) | o <- [0 .. nOut - 1]]
    b = snd (weights seed nOut 1 2)
    tap o p = ((p * c) + o `div` mult, dw !! o !! p)
    tables :: Int -> Int -> Int -> ([[Int]], [[Int]])
    tables pe t s =
      ( [[fst (tap (g * pe + kk) (r * s + j)) | kk <- [0 .. pe - 1], j <- [0 .. s - 1]] | g <- [0 .. nOut `div` pe - 1], r <- [0 .. t - 1]]
      , [[snd (tap (g * pe + kk) (r * s + j)) | kk <- [0 .. pe - 1], j <- [0 .. s - 1]] | g <- [0 .. nOut `div` pe - 1], r <- [0 .. t - 1]] )
    bW :: C.KnownNat p => Int -> [Vec p Value]
    bW pe = [vec [fromIntegral (b !! (g * pe + kk)) | kk <- [0 .. pe - 1]] | g <- [0 .. nOut `div` pe - 1]]
    full = [[if ch == o `div` mult then dw !! o !! pos else 0 | pos <- [0 .. k * k - 1], ch <- [0 .. c - 1]] | o <- [0 .. nOut - 1]]
    imgs = images (seed + 2) 3 6 5 3 4096
    ref = concatMap (refConv 3 6 5 full b id) imgs
    (t1, w1) = tables 9 1 9
    (t3, w3) = tables 3 3 3
    blk1, blk3 :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 3 Value) (Vec 9 Value)
    blk1 = slidingWindow @3 @6 @5 @3
      |> grouped @8 @27 @1 @9 @1 @9 (vec (map (vec . map fromIntegral) t1)) (vecRom (vec (map (vec . map fromIntegral) w1))) (listRom (bW 9))
    blk3 = slidingWindow @3 @6 @5 @3
      |> grouped @8 @27 @3 @3 @3 @3 (vec (map (vec . map fromIntegral) t3)) (vecRom (vec (map (vec . map fromIntegral) w3))) (listRom (bW 3))
      |> collect @3 @3
    codesOf :: (C.KnownNat a, C.KnownNat b) => [[Int]] -> Vec a (Vec b Pow2)
    codesOf = vec . map (vec . map (\w' -> maybe (error "not 0 or +-2^j") id (pow2Code (toInteger w'))))
    fix1, fix3 :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 3 Value) (Vec 9 Value)
    fix1 = slidingWindow @3 @6 @5 @3
      |> groupedFixed @8 @27 @1 @9 @1 @9 (vec (map (vec . map fromIntegral) t1)) (codesOf w1) (listRom (bW 9))
    fix3 = slidingWindow @3 @6 @5 @3
      |> groupedFixed @8 @27 @3 @3 @3 @3 (vec (map (vec . map fromIntegral) t3)) (codesOf w3) (listRom (bW 3))
      |> collect @3 @3

-- | A small CNN of every block: 1x10x10 -> conv 3 (4 ch, ReLU) -> 4x8x8 ->
-- pool 2 -> 4x4x4 -> conv 3 (3 ch, ReLU) -> 3x2x2 -> pool 2 -> 3x1x1 -> dense
-- 3 -> 2, against the chain of list references. The slowest block is the
-- first dense: 64 windows of 1 + 5 cycles per image.
cnnChecks :: [Check]
cnnChecks = imageChecks "small CNN (conv, pool, conv, pool, dense)" blk imgs ref (4 * 64 * 6 + 200)
  where
    (w1, b1) = weights 21 4 9 4096
    (w2, b2) = weights 23 3 36 4096
    (w3, b3) = weights 25 2 3 32768
    (w1W, b1W) = romsFor @9 @1 @4 w1 b1
    (w2W, b2W) = romsFor @4 @3 @1 w2 b2
    (w3W, b3W) = romsFor @1 @1 @2 w3 b3
    imgs = images 27 4 10 10 1 512
    ref = concat
      [ [[refDot 8 bo wo p | (wo, bo) <- zip w3 b3] | p <- p2]
      | img <- imgs
      , let c1 = refConv 3 10 10 w1 b1 (max 0) img
            p1 = refPool 2 8 8 c1
            c2 = refConv 3 4 4 w2 b2 (max 0) p1
            p2 = refPool 2 2 2 c2 ]
    blk :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 1 Value) (Vec 2 Value)
    blk = slidingWindow @3 @10 @10 @1 |> dense @8 @1 @1 @9 @1 @4 (listRom w1W) (listRom b1W) |> actS relu
            |> maxPool @2 @8 @8 @4
            |> slidingWindow @3 @4 @4 @4 |> dense @8 @1 @9 @4 @3 @1 (listRom w2W) (listRom b2W) |> actS relu
            |> collect @3 @1 |> maxPool @2 @2 @2 @3
            |> dense @8 @1 @3 @1 @1 @2 (listRom w3W) (listRom b3W)

-- ---------------------------------------------------------------------------
-- Several pixels per beat (Blocks.Wide)

-- | p neighbouring pixels as one.
wide :: Int -> [[Int]] -> [[Int]]
wide p = map concat . chunks p

-- | 'windowWide' gives the windows of 'slidingWindowCrop', p per beat; in the
-- cycle budget: one beat per cycle.
windowWideChecks
  :: forall p k h w c ho wo.
     ( KnownNat p, KnownNat k, KnownNat h, KnownNat w, KnownNat c, KnownNat ho, KnownNat wo
     , 1 <= p, 1 <= k, 1 <= h, 1 <= C.Div w p )
  => Int -> [Check]
windowWideChecks seed =
  imageChecks (printf "%d pixels per beat: window %d on %dx%dx%d, crop %dx%d" p k h w c ho wo) (windowWide @p @k @h @w @c @ho @wo)
    (map (wide p) imgs) ref (3 * h * w `div` p + 4)
  where
    (p, k, h, w, c) = (natToNum @p, natToNum @k, natToNum @h, natToNum @w, natToNum @c) :: (Int, Int, Int, Int, Int)
    (ho, wo) = (natToNum @ho, natToNum @wo) :: (Int, Int)
    imgs = images seed 3 h w c 32768
    ref = concat [wide p [win | (n, win) <- zip [0 :: Int ..] (refWindow k h w img), n `div` (w - k + 1) < ho, n `mod` (w - k + 1) < wo] | img <- imgs]

poolWideChecks
  :: forall m h w c. (KnownNat m, KnownNat h, KnownNat w, KnownNat c, 1 <= m, 1 <= h, 1 <= C.Div w (2 * m))
  => Int -> [Check]
poolWideChecks seed =
  imageChecks (printf "%d pixels per beat: maxPool on %dx%dx%d" (2 * m) h w c) (maxPoolWide @m @h @w @c) (map (wide (2 * m)) imgs)
    (concatMap (wide m . refPool 2 h w) imgs) (3 * h * w `div` (2 * m) + 4)
    ++ imageChecks (printf "%d pixels per beat: maxPool and narrow on %dx%dx%d" (2 * m) h w c)
         (maxPoolWide @m @h @w @c |> narrow @4 @m @c) (map (wide (2 * m)) imgs) (concatMap (refPool 2 h w) imgs) (3 * h * w `div` (2 * m) + 20)
  where
    (m, h, w, c) = (natToNum @m, natToNum @h, natToNum @w, natToNum @c) :: (Int, Int, Int, Int)
    imgs = images seed 3 h w c 32768

-- | conv 3x3 (2 -> 4 channels, two groups of 2) |> max pooling, p = 2 and 4 pixels per beat.
convWideChecks :: [Check]
convWideChecks =
  imageChecks "2 pixels per beat: conv and pool" blk2 (map (wide 2) imgs) ref (4 * 48 * 2 * 9 + 200)
    ++ imageChecks "4 pixels per beat: conv and pool" blk4 (map (wide 4) imgs) ref (4 * 24 * 2 * 9 + 200)
  where
    (w1, b1) = weights 81 4 18 4096
    (w1W, b1W) = romsFor @9 @2 @2 w1 b1
    imgs = images 83 4 10 12 2 512
    -- 10 x 12 -> 8 x 10, of which 8 x 8 are computed
    ref = concat [refPool 2 8 8 [px | (n, px) <- zip [0 :: Int ..] (refConv 3 10 12 w1 b1 (max 0) img), n `mod` 10 < 8] | img <- imgs]
    layer :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 18 Value) (Vec 4 Value)
    layer = dense @8 @1 @2 @9 @2 @2 (listRom w1W) (listRom b1W) |> actS relu |> collect @2 @2
    blk2 :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 4 Value) (Vec 4 Value)
    blk2 = windowWide @2 @3 @10 @12 @2 @8 @8 |> lanes @2 layer |> maxPoolWide @1 @8 @8 @4
    blk4 :: C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec 8 Value) (Vec 4 Value)
    blk4 = windowWide @4 @3 @10 @12 @2 @8 @8 |> lanes @4 layer |> maxPoolWide @2 @8 @8 @4 |> narrow @4 @2 @4

-- ---------------------------------------------------------------------------

main :: IO ()
main = do
  failures <- newIORef (0 :: Int)
  let checks =
        throughputChecks
          ++ streamChecks "skid" skid id
          ++ streamChecks "mapS" (mapS (C.map negate)) (C.map negate)
          ++ streamChecks "skid |> relu |> skid |> skid" (skid |> actS relu |> skid |> skid) (C.map relu)
          ++ fixedChecks
          ++ lutChecks
          --               ni q  s  nf pe
          ++ denseChecks @6 @1 @1 @4 @1 1   -- fully serial: one MAC
          ++ denseChecks @3 @2 @1 @2 @4 2   -- 6 -> 8, two groups of 4
          ++ denseChecks @3 @4 @1 @1 @3 3   -- 12 -> 3, all neurons in parallel
          ++ denseChecks @1 @3 @1 @3 @2 4   -- whole input in one beat
          ++ denseChecks @1 @1 @1 @1 @1 5   -- 1 -> 1
          ++ denseChecks @2 @8 @1 @2 @5 6   -- 16 -> 10, saturating weights
          ++ denseChecks @3 @2 @2 @2 @4 8   -- SIMD 2: 12 -> 8, beats of 4
          ++ denseChecks @2 @1 @4 @1 @3 10  -- SIMD 4, one slice per beat, saturating
          ++ denseChecks @1 @2 @3 @3 @2 7   -- SIMD 3, whole input in one beat
          ++ denseChecks @4 @1 @8 @2 @2 12  -- SIMD 8: 32 -> 4, saturating
          ++ shift2Checks
          ++ accChecks
          ++ denseShiftChecks @6 @1 @1 @4 @1 21  -- one product per cycle
          ++ denseShiftChecks @3 @2 @2 @2 @4 22
          ++ denseShiftChecks @1 @2 @3 @3 @2 23
          ++ denseShiftChecks @4 @1 @8 @2 @2 24
          --                 k  h  w  c
          ++ windowChecks   @3 @5 @6 @2 31
          ++ windowChecks   @1 @3 @4 @3 32  -- 1x1: every pixel
          ++ windowChecks   @2 @4 @4 @1 33
          ++ windowChecks   @3 @3 @3 @1 34  -- one window per image
          ++ windowCropChecks @3 @7 @6 @2 @3 @2 35
          ++ windowCropChecks @3 @13 @13 @1 @10 @10 36 -- as network A's second conv before floor pooling
          --               p  h  w  c
          ++ padChecks      @1 @4 @5 @3 37
          ++ padChecks      @2 @3 @3 @1 38
          ++ padChecks      @0 @3 @4 @2 39  -- p = 0: passes the image through
          --                  k  p  h  w  c
          ++ padWindowChecks @3 @1 @5 @6 @3 40  -- 'same' 3x3 on a colour image
          ++ padWindowChecks @5 @2 @4 @4 @1 44  -- 'same' 5x5, kernel larger than the image
          ++ padWindowChecks @3 @1 @1 @1 @2 45  -- 1x1 image
          ++ poolChecks     @2 @6 @6 @2 41
          ++ poolChecks     @2 @11 @11 @3 42 -- floor: last row and column dropped
          ++ poolChecks     @3 @7 @9 @1 43
          ++ collectChecks
          ++ convChecks 50                 -- saturating weights
          ++ convChecks 51
          ++ cnnChecks
          --                 n  nf pe t  s
          ++ groupedChecks @9  @1 @1 @9 @1 60  -- one output, serial
          ++ groupedChecks @12 @2 @3 @2 @2 61  -- 6 outputs in 2 groups, s 2
          ++ groupedChecks @27 @4 @6 @1 @3 62  -- one read per group
          ++ groupedChecks @5  @3 @2 @4 @1 63  -- inputs read several times
          ++ groupedChecks @72 @2 @12 @3 @3 64 -- saturating weights
          ++ groupedFixedChecks @9  @1 @1 @9 @1 70  -- one output, serial
          ++ groupedFixedChecks @12 @2 @3 @2 @2 71  -- 6 outputs in 2 groups, s 2
          ++ groupedFixedChecks @27 @4 @6 @1 @3 72  -- one read per group
          ++ groupedFixedChecks @5  @3 @2 @4 @1 73  -- inputs read several times
          ++ groupedFixedChecks @72 @2 @12 @3 @3 74 -- large shifts saturate
          ++ depthwiseChecks 65
          ++ depthwiseChecks 66                -- saturating weights
          ++ basisChecks 67
          --                  p  k  h  w  c  ho wo
          ++ windowWideChecks @2 @3 @6 @6 @2 @4 @4 84
          ++ windowWideChecks @2 @3 @28 @28 @1 @24 @24 85  -- the MNIST CNN's first convolution
          ++ windowWideChecks @2 @1 @3 @4 @3 @3 @4 86
          ++ windowWideChecks @2 @5 @8 @10 @1 @4 @6 87
          ++ windowWideChecks @2 @2 @5 @6 @2 @4 @4 88      -- even kernel
          ++ windowWideChecks @4 @3 @28 @28 @1 @24 @24 92
          ++ windowWideChecks @4 @3 @6 @12 @2 @4 @8 93
          ++ windowWideChecks @4 @1 @3 @8 @3 @3 @8 94
          ++ windowWideChecks @4 @5 @8 @12 @1 @4 @8 95
          ++ windowWideChecks @4 @2 @5 @8 @2 @4 @4 96
          ++ windowWideChecks @4 @7 @9 @16 @1 @3 @8 97     -- lag of two beats
          ++ poolWideChecks @1 @6 @6 @2 89
          ++ poolWideChecks @1 @5 @8 @3 90                 -- floor: last row dropped
          ++ poolWideChecks @2 @6 @12 @2 98
          ++ poolWideChecks @2 @5 @8 @1 99
          ++ convWideChecks
  mapM_ (\(name, ok) -> do
           unless ok (modifyIORef failures (+ 1))
           putStrLn ((if ok then "ok    " else "FAIL  ") ++ name)) checks
  n <- readIORef failures
  printf "%d checks, %d failed\n" (length checks) n
  unless (n == 0) exitFailure
