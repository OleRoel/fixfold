-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE RankNTypes #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise -fplugin GHC.TypeLits.KnownNat.Solver #-}

-- | Golden test of a generated design: simulate @Net.net@ (from
-- @fixfold generate@) cycle by cycle on the input vectors of a golden
-- file (docs/formats.md, section 3) and compare every output value.
--
-- > golden-test GOLDEN.txt [VECTORS]
--
-- The golden file's hash must equal the generated module's 'Net.netHash',
-- otherwise the two describe different networks. Every vector is run twice:
-- without stalls (and the cycles per vector are reported) and with random
-- stalls on both sides of the stream.
--
-- Not built by cabal (Net.hs is generated): `make golden` compiles it with
-- cabal exec ghc.
module Main (main) where

import Clash.Prelude (KnownNat, Vec)
import qualified Clash.Prelude as C
import qualified Clash.Sized.Vector as V
import Control.Monad (forM_, unless, when)
import Data.List (findIndices)
import Data.Maybe (fromJust)
import Numeric (readHex, showHex)
import System.Environment (getArgs)
import System.Exit (exitFailure)
import Text.Printf (printf)

import Blocks.Domain (Dom100)
import Blocks.Fixed (Value)
import Blocks.Sim (runBlock, transferred)
import Blocks.Stream (Block)
import qualified Net

data Golden = Golden
  { gFrac :: Int
  , gBits :: Int
  , gHash :: Integer
  , gVecs :: [([Int], [Int], Int)] -- ^ (inputs, outputs, argmax)
  }

parseGolden :: String -> Either String Golden
parseGolden txt = do
  let ls = [words l | l <- lines txt, not (null (words l)), take 1 l /= "#"]
      field k = case [v | (k' : v : _) <- ls, k' == k] of
        v : _ -> Right v
        [] -> Left ("no '" ++ k ++ "' line")
  f <- read <$> field "frac"
  let b = either (const 16) read (field "bits")
  h <- field "hash" >>= \v -> case readHex (drop 2 v) of
    [(x, "")] -> Right x
    _ -> Left ("bad hash " ++ v)
  let ins = [map read vs | ("in" : vs) <- ls]
      outs = [(map read (takeWhile (/= "argmax") vs), read (last vs)) | ("out" : vs) <- ls]
  when (length ins /= length outs) $ Left "unequal numbers of 'in' and 'out' lines"
  Right (Golden f b h [(i, o, a) | (i, (o, a)) <- zip ins outs])

-- | Pseudo-random Bools with probability p of True (LCG, deterministic).
bools :: Int -> Double -> [Bool]
bools seed p = map (\x -> fromIntegral ((x `div` 65536) `mod` 1000) < p * 1000) (drop 1 (iterate lcg seed))
  where
    lcg x = (x * 1103515245 + 12345) `mod` 2147483648

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = take n xs : chunks n (drop n xs)

-- | Run the network on the vectors: the output values per vector, and the
-- cycle of the last output beat of every vector.
simulate
  :: forall bi pin pe. (KnownNat bi, KnownNat pin, KnownNat pe)
  => (C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec pin (C.Signed bi)) (Vec pe Value))
  -> Int -> [Bool] -> [Bool] -> [[Int]] -> ([[Int]], [Int])
simulate blk nOut idle ready xs = (outputs, lastBeats)
  where
    pin = C.natToNum @pin
    pe = C.natToNum @pe
    beatsPerVec = nOut `div` pe
    beats = [fromJust (V.fromList (map fromIntegral c)) | x <- xs, c <- chunks pin x]
    -- generous bound; the trace is lazy, only what is needed is simulated
    t = runBlock blk idle ready (100 * (length beats + 2000) * length xs) beats
    outBeats = take (beatsPerVec * length xs) (transferred t)
    outputs = chunks nOut (map (fromIntegral :: Value -> Int) (concatMap C.toList outBeats))
    lastBeats =
      take (length xs)
        [k | (k, j) <- zip (findIndices (\(d, r) -> r && maybe False (const True) d) t) [1 :: Int ..], j `mod` beatsPerVec == 0]

main :: IO ()
main = do
  args <- getArgs
  (path, limit) <- case args of
    [p] -> pure (p, Nothing)
    [p, n] -> pure (p, Just (read n))
    _ -> putStrLn "usage: golden-test GOLDEN.txt [VECTORS]" >> exitFailure
  g <- either (\e -> putStrLn (path ++ ": " ++ e) >> exitFailure) pure . parseGolden =<< readFile path
  unless (gHash g == Net.netHash && gFrac g == Net.fracBits && gBits g == Net.valueBits) $ do
    printf "%s: network 0x%s, Q%d.%d; the generated Net.hs is 0x%s, Q%d.%d (regenerate from the matching model)\n"
      path (showHex (gHash g) "") (gBits g - gFrac g) (gFrac g) (showHex Net.netHash "") (Net.valueBits - Net.fracBits) Net.fracBits
    exitFailure
  let vecs = maybe id take limit (gVecs g)
      xs = [streamOrder i | (i, _, _) <- vecs]
      nOut = case vecs of (_, o, _) : _ -> length o; [] -> 0
  printf "%s: network 0x%s, %d vectors\n" path (showHex (gHash g) "") (length vecs)

  let runs =
        [ ("no stalls", simulate Net.net nOut [False] [True] xs)
        , ("random stalls", simulate Net.net nOut (bools 7 0.3) (bools 11 0.6) xs)
        ]
  failures <- sum <$> mapM (uncurry (report vecs)) runs
  -- the cycle counts the generator promised (no stalls)
  let noStallBeats = case runs of (_, (_, lb)) : _ -> lb; [] -> []
      gaps0 = zipWith (-) (drop 1 noStallBeats) noStallBeats
      measuredLatency = case noStallBeats of k : _ -> k - 1; [] -> 0
      cycleFails =
        [ printf "  %s: generator says %d, measured %d\n" what want got :: IO ()
        | (what, want, got) <-
            ("latency", Net.latencyCycles, measuredLatency)
              : [("cycles per vector", Net.throughputCycles, gap) | gap <- gaps0]
        , want /= got ]
  if null cycleFails
    then printf "cycle counts as generated: %d per vector, latency %d\n" Net.throughputCycles Net.latencyCycles
    else putStrLn "cycle counts differ from the generator's:" >> sequence_ cycleFails
  if failures == 0 && null cycleFails then putStrLn "PASS" else putStrLn "FAIL" >> exitFailure

-- | A golden input vector (ONNX order) in the order of the stream: for an
-- image of several channels (Net.InPlane pixels per channel) one pixel, all
-- channels, after the other.
streamOrder :: [Int] -> [Int]
streamOrder x
  | plane == 0 = x
  | otherwise = [x !! (ch * plane + pix) | pix <- [0 .. plane - 1], ch <- [0 .. length x `div` plane - 1]]
  where
    plane = C.natToNum @Net.InPlane :: Int

-- | Print the result of one run; the number of failed vectors.
report :: [([Int], [Int], Int)] -> String -> ([[Int]], [Int]) -> IO Int
report vecs name (outs, lastBeats) = do
  let bad = [(k, o, y) | (k, (_, o, _), y) <- zip3 [1 :: Int ..] vecs outs, o /= y]
      missing = length vecs - length outs
      argmaxOk = length [() | ((_, _, a), y) <- zip vecs outs, argmax y == a]
      gaps = zipWith (-) (drop 1 lastBeats) lastBeats
  printf "%-14s %d/%d vectors bit-exact, argmax %d/%d" name (length outs - length bad) (length vecs) argmaxOk (length vecs)
  unless (null gaps) $ printf ", %d..%d cycles per vector" (minimum gaps) (maximum gaps)
  -- without stalls the source's first beat is on the bus in cycle 2 (after reset) and taken at once
  case lastBeats of
    k : _ | name == "no stalls" -> printf ", first vector %d cycles" (k - 1)
    _ -> pure ()
  printf "\n"
  forM_ (take 3 bad) $ \(k, o, y) -> printf "  vector %d: expected %s\n             got      %s\n" k (show o) (show y)
  pure (length bad + missing)
  where
    -- first index of the maximum
    argmax ys = negate (snd (maximum (zip ys [0 :: Int, -1 ..])))
