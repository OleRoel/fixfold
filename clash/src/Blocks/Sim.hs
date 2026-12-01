-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}

-- | Simulation helpers for testing blocks (not synthesisable): a source that
-- keeps the stream rules, a sink with a given ready pattern, and a checker
-- for the rules on a block's output.
module Blocks.Sim
  ( Trace
  , runBlock
  , transferred
  , holdViolations
  ) where

import Clash.Prelude
import Clash.Signal.Internal (Signal ((:-)))
import qualified Prelude as P

import Blocks.Stream (Block, Fwd, Ready)

-- | The output bus, cycle by cycle: (data, ready from the sink).
type Trace b = [(Maybe b, Bool)]

-- | Cycles the source waits after reset (beats taken during reset are lost).
resetCycles :: Int
resetCycles = 2

-- | Run a block for @n@ cycles. The source sends @xs@ in order; in a cycle
-- where it has no beat on the bus and @idle@ says True, it waits. The sink's
-- ready follows @ready@. Both patterns are cycled (and must not be empty).
runBlock
  :: forall dom a b. (KnownDomain dom, NFDataX a, NFDataX b)
  => (HiddenClockResetEnable dom => Block dom a b)
  -> [Bool] -> [Bool] -> Int -> [a] -> Trace b
runBlock blk idle ready n xs =
  P.take n (samples (bundle (o, rdy)))
  where
    rdy = fromList_lazy (P.cycle ready) :: Ready dom
    (o, rIn) = withClockResetEnable clockGen resetGen enableGen blk (i, rdy)
    i = source (P.replicate resetCycles True P.++ P.cycle idle) xs rIn

    samples :: Signal dom x -> [x]
    samples (s :- ss) = s : samples ss

-- | Source: holds each beat until it is taken (the head of every cycle does
-- not look at that cycle's ready, so valid never depends on ready).
source :: [Bool] -> [a] -> Ready dom -> Fwd dom a
source = go False
  where
    go _ _ [] _ = pure Nothing
    go h [] ys rs = go h (P.repeat False) ys rs
    go holding (g : gs) ys@(y : ys') ~(r :- rs)
      | not holding && g = Nothing :- go False gs ys rs
      | otherwise = Just y :- (if r then go False gs ys' rs else go True gs ys rs)

-- | The beats the sink took, in order.
transferred :: Trace b -> [b]
transferred t = [y | (Just y, True) <- t]

-- | Cycles (0-based) where a beat that was not taken was dropped or changed
-- in the next cycle.
holdViolations :: Eq b => Trace b -> [Int]
holdViolations t =
  [k | (k, (Just y, False), (y', _)) <- P.zip3 [0 ..] t (P.drop 1 t), y' /= Just y]
