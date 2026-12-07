-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE RankNTypes #-}

-- | Cycle counts of a generated network, by simulation. @fixfold generate@
-- measures every CNN with these (it does not compute a CNN's timing): it
-- builds a small program with the generated modules that prints the result
-- of 'netCyclesReport' or 'coreCyclesReport', and writes the counts into the
-- generated files.
--
-- The timing does not depend on the data: the inputs are zeros.
module Blocks.Measure
  ( netCycles
  , netCyclesReport
  , coreCycles
  , coreCyclesReport
  ) where

import Clash.Prelude (BitVector, Bit, HiddenClockResetEnable, KnownNat, Signal, Signed, Vec)
import qualified Clash.Prelude as C
import Data.List (findIndices)

import Blocks.Domain (Dom100)
import Blocks.Fixed (Value)
import Blocks.Sim (runBlock)
import Blocks.Stream (Block)

-- | Latency and throughput of a network block (the generated @net@, with its
-- @InBeats@ and @OutBeats@): three vectors, the source offering one beat per
-- cycle, the sink always ready.
--
-- Latency: cycles from the first input beat to the last output beat of the
-- first vector, inclusive, from an empty pipeline (as the generator's latency
-- of a dense chain; the nn_core wrapper starts every inference that way).
-- Throughput: the largest gap between the last output beats of consecutive
-- vectors. 'Nothing' if the block gives fewer than three vectors.
netCycles
  :: forall bi pin pe. (KnownNat bi, KnownNat pin, KnownNat pe)
  => (HiddenClockResetEnable Dom100 => Block Dom100 (Vec pin (Signed bi)) (Vec pe Value))
  -> Int -> Int -> Maybe (Int, Int)
netCycles blk inBeats outBeats = case ks of
  -- the source's first beat is on the bus in cycle 2 (after reset) and taken at once
  k : _ : _ : _ -> Just (k - 1, maximum (zipWith (-) (drop 1 ks) ks))
  _ -> Nothing
  where
    n = 3
    beats = replicate (n * inBeats) (C.repeat 0)
    t = runBlock blk [False] [True] maxBound beats
    taken (d, r) = r && maybe False (const True) d
    ks = take n [k | (k, j) <- zip (findIndices taken t) [1 :: Int ..], j `mod` outBeats == 0]

-- | 'netCycles' as the line @fixfold generate@ reads: @latency L throughput T@.
netCyclesReport
  :: forall bi pin pe. (KnownNat bi, KnownNat pin, KnownNat pe)
  => (HiddenClockResetEnable Dom100 => Block Dom100 (Vec pin (Signed bi)) (Vec pe Value))
  -> Int -> Int -> String
netCyclesReport blk inBeats outBeats = case netCycles blk inBeats outBeats of
  Just (l, t) -> "latency " ++ show l ++ " throughput " ++ show t
  Nothing -> "no output"

-- | The CYCLES register of a generated nn_core (its @core@) after one
-- inference, over the bus: one START on the (zero) input buffer, then CYCLES
-- read every cycle until it is set. For a CNN this is more than the network's
-- latency + Blocks.Avalon.avalonOverhead: under backpressure the wrapper's
-- input queue loses cycles. 'Nothing' if CYCLES stays 0 for 10^7 cycles.
coreCycles
  :: (HiddenClockResetEnable Dom100
      => Signal Dom100 (BitVector 12) -> Signal Dom100 Bit -> Signal Dom100 Bit
      -> Signal Dom100 (BitVector 32) -> Signal Dom100 (BitVector 32))
  -> Maybe Integer
coreCycles core = case filter (/= 0) (take 10000000 vals) of
  v : _ -> Just (toInteger v)
  [] -> Nothing
  where
    nop = (0, 0, 0, 0) :: (BitVector 12, Bit, Bit, BitVector 32)
    start = (0x1, 0, 1, 1)
    rdCycles = (0x7, 1, 0, 0)
    ins = replicate 4 nop ++ [start] ++ repeat rdCycles
    outs = C.simulate @Dom100 (\s -> let (a, r, w, d) = C.unbundle s in core a r w d) ins
    -- readdata belongs to the read one cycle earlier; CYCLES is 0 until the first run ends
    vals = drop 6 outs

-- | 'coreCycles' as the line @fixfold generate@ reads: @cycles C@.
coreCyclesReport
  :: (HiddenClockResetEnable Dom100
      => Signal Dom100 (BitVector 12) -> Signal Dom100 Bit -> Signal Dom100 Bit
      -> Signal Dom100 (BitVector 32) -> Signal Dom100 (BitVector 32))
  -> String
coreCyclesReport core = maybe "no result" (\c -> "cycles " ++ show c) (coreCycles core)
