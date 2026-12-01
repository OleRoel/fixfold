-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE NoImplicitPrelude #-}

-- | Valid/ready streams between blocks (docs/design.md, "Decisions").
--
-- Forward, a stream is @Signal dom (Maybe a)@: 'Just' is the valid flag.
-- Backward, the consumer drives a 'Bool' ready. A beat transfers in a cycle
-- where the data is 'Just' and ready is high.
--
-- Rules every block keeps (as AXI-Stream):
--
-- * valid and data never depend combinationally on ready;
-- * once valid, the same beat stays on the bus until it is taken.
--
-- Ready may depend combinationally on the downstream ready ('mapS' passes it
-- through). 'skid' cuts both paths where a chain gets too long.
module Blocks.Stream
  ( Fwd
  , Ready
  , Block
  , (|>)
  , mapS
  , skid
  ) where

import Clash.Prelude
import Data.Maybe (isJust, isNothing)

-- | Data from producer to consumer.
type Fwd dom a = Signal dom (Maybe a)

-- | Ready from consumer to producer.
type Ready dom = Signal dom Bool

-- | A streaming block: (input stream, ready from downstream)
-- -> (output stream, ready to upstream).
type Block dom a b = (Fwd dom a, Ready dom) -> (Fwd dom b, Ready dom)

infixl 1 |>

-- | Chain two blocks: the output of the first feeds the second, the second's
-- ready goes back to the first.
(|>) :: Block dom a b -> Block dom b c -> Block dom a c
(f |> g) (i, rdyOut) = (o, rdyIn)
  where
    (m, rdyIn) = f (i, rdyM)
    (o, rdyM) = g (m, rdyOut)

-- | Apply a function to every beat. Combinational: no latency, no register.
mapS :: (a -> b) -> Block dom a b
mapS f (i, rdy) = (fmap (fmap f) i, rdy)

-- | Register slice (skid buffer): one cycle of latency, full throughput, and
-- both the forward data and the ready to upstream come straight from
-- registers, so it breaks combinational paths in both directions.
--
-- State: the beat on the output, and a second beat caught in the cycle the
-- output was not taken while upstream still saw ready high.
skid :: forall dom a. (HiddenClockResetEnable dom, NFDataX a) => Block dom a a
skid (i, rdy) = unbundle (moore step out (Nothing, Nothing) (bundle (i, rdy)))
  where
    out :: (Maybe a, Maybe a) -> (Maybe a, Bool)
    out (o, s) = (o, isNothing s)

    step :: (Maybe a, Maybe a) -> (Maybe a, Bool) -> (Maybe a, Maybe a)
    step (o, s) (inp, r) = case s of
      Just x
        | taken -> (Just x, Nothing)
        | otherwise -> (o, s)
      Nothing -- ready to upstream is high: a Just on inp is accepted
        | taken || isNothing o -> (inp, Nothing)
        | otherwise -> (o, inp)
      where
        taken = isJust o && r
