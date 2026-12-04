-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE RankNTypes #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise -fplugin GHC.TypeLits.KnownNat.Solver #-}

-- | Cycle counts of a generated network (Net.hs), by simulation: fixfold
-- generate runs this (`make measure GEN_DIR=...`) for CNNs, whose timing it
-- does not compute, and writes the result into Net.hs, NNCore.hs and
-- golden.txt.
--
-- Three vectors of zeros, the source offering one beat per cycle, the sink
-- always ready (the timing does not depend on the data). Prints
--
-- > latency L throughput T
--
-- L: cycles from the first input beat to the last output beat of the first
-- vector, inclusive, from an empty pipeline (as Gen.Clash.latency; the
-- nn_core wrapper starts every inference that way). T: the largest gap
-- between the last output beats of consecutive vectors.
--
-- Not built by cabal (Net.hs is generated).
module Main (main) where

import Clash.Prelude (KnownNat, Vec)
import qualified Clash.Prelude as C
import Data.List (findIndices)
import Text.Printf (printf)

import Blocks.Domain (Dom100)
import Blocks.Fixed (Value)
import Blocks.Sim (runBlock)
import Blocks.Stream (Block)
import qualified Net

lastBeats
  :: forall bi pin pe. (KnownNat bi, KnownNat pin, KnownNat pe)
  => (C.HiddenClockResetEnable Dom100 => Block Dom100 (Vec pin (C.Signed bi)) (Vec pe Value))
  -> Int -> Int -> Int -> [Int]
lastBeats blk inBeats outBeats n =
  take n [k | (k, j) <- zip (findIndices taken t) [1 :: Int ..], j `mod` outBeats == 0]
  where
    beats = replicate (n * inBeats) (C.repeat 0)
    t = runBlock blk [False] [True] maxBound beats
    taken (d, r) = r && maybe False (const True) d

main :: IO ()
main = do
  let ks = lastBeats Net.net (C.natToNum @Net.InBeats) (C.natToNum @Net.OutBeats) 3
      gaps = zipWith (-) (drop 1 ks) ks
  -- the source's first beat is on the bus in cycle 2 (after reset) and taken at once
  case ks of
    k : _ -> printf "latency %d throughput %d\n" (k - 1) (maximum gaps)
    [] -> putStrLn "no output"
