-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | Two pixels per beat: the front of a CNN whose input would otherwise take
-- h * w cycles per image (one pixel per beat, 'Blocks.Window').
--
-- A pair stream carries an h x w image of even width w as h * w / 2 beats of
-- the pixels (y, 2i) and (y, 2i + 1), the left one first. The generator builds
--
-- > windowPair |> twin (dense ... |> actS ... |> collect ...) |> maxPoolPair
--
-- for a first convolution with an odd kernel and no padding in front of a 2 x 2
-- max pooling. The kernel being odd, the two windows completed by a beat are
-- the output pixels (y, 2i) and (y, 2i + 1), so a pair is always the upper or
-- lower half of one pooling cell: the pooling takes a pair per cycle and puts
-- out single pixels again, at most one per cycle and h * w / 4 per image. The
-- blocks behind it are those of a one-pixel stream.
module Blocks.Pair
  ( windowPair
  , twin
  , maxPoolPair
  ) where

import Clash.Prelude
import Data.Maybe (isJust, isNothing)

import Blocks.Stream (Block)

-- | 'Blocks.Window.slidingWindowCrop' on a pair stream: the windows of the
-- top-left ho x wo output pixels, two per beat (each k * k * c values in the
-- order of 'Blocks.Window'). @k@ must be odd, @w@ and @wo@ even (the generator
-- checks; the types do not). One beat per cycle.
--
-- As there, the line buffer is block RAM, one word per column pair: w / 2
-- words of 2 (k-1) c values. Registers: k + 1 columns of k * c values (the
-- right pixel's window is columns 0 .. k-1, newest first, the left one's
-- 1 .. k) and the output beat.
windowPair
  :: forall k h w c ho wo a dom.
     ( HiddenClockResetEnable dom, KnownNat k, KnownNat h, KnownNat w, KnownNat c, KnownNat ho, KnownNat wo
     , 1 <= k, 1 <= h, 2 <= w, 1 <= Div w 2, NFDataX a, Num a )
  => Block dom (Vec (2 * c) a) (Vec (2 * (k * k * c)) a)
windowPair (inp, rdy) = (out, up)
  where
    -- columns 2i and 2i + 1 of the k-1 rows above, newest row first
    line :: Signal dom (Vec 2 (Vec (k - 1) (Vec c a)))
    line = blockRam (repeat (repeat (repeat (repeat 0))) :: Vec (Div w 2) (Vec 2 (Vec (k - 1) (Vec c a)))) rdAddr wr
    (out, up, rdAddr, wr) = unbundle (mealy step s0 (bundle (inp, rdy, line)))

    s0 :: (Vec (k + 1) (Vec k (Vec c a)), Index h, Index (Div w 2), Maybe (Vec (2 * (k * k * c)) a))
    s0 = (repeat (repeat (repeat 0)), 0, 0, Nothing)

    k1 = natToNum @k - 1 :: Int

    step (cols, y, x, o) (i, r, above) = ((cols', y', x', o'), (o, room, x', wrOp))
      where
        room = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (cols', y', x', o', wrOp) = case i of
          Just v | room ->
            let (left, right) = splitAt (SNat @c) v :: (Vec c a, Vec c a)
                colL = left :> (above !! (0 :: Index 2)) :: Vec k (Vec c a)
                colR = right :> (above !! (1 :: Index 2)) :: Vec k (Vec c a)
                colsN = colR +>> (colL +>> cols)
                xi = 2 * fromEnum x
                full = fromEnum y >= k1 && xi >= k1
                       && fromEnum y - k1 < natToNum @ho && xi - k1 < natToNum @wo
                -- the window whose newest column is d columns back
                win :: Int -> Vec (k * k * c) a
                win d = concat (concat (map (\ii -> map (\jj -> (colsN !! (d + k1 - fromEnum jj)) !! (k1 - fromEnum ii)) indicesI) (indicesI @k)))
                (yN, xN)
                  | x /= maxBound = (y, x + 1)
                  | y /= maxBound = (y + 1, 0)
                  | otherwise = (0, 0)
             in (colsN, yN, xN, if full then Just (win 1 ++ win 0) else kept, Just (x, init colL :> init colR :> Nil))
          _ -> (cols, y, x, kept, Nothing)

-- | Two copies of a block side by side, one per half of the beat. The copies
-- run in lockstep: both get a beat and the same ready in the same cycle, and
-- the timing of the blocks never depends on the data, so their valid and
-- ready signals are always equal (the first copy's ready is used).
twin
  :: forall n m a b dom. KnownNat n
  => Block dom (Vec n a) (Vec m b) -> Block dom (Vec (2 * n) a) (Vec (2 * m) b)
twin blk (i, rdy) = (liftA2 (liftA2 (++)) o0 o1, up)
  where
    halves = fmap (splitAt (SNat @n)) <$> i :: Signal dom (Maybe (Vec n a, Vec n a))
    (o0, up) = blk (fmap fst <$> halves, rdy)
    (o1, _) = blk (fmap snd <$> halves, rdy)

-- | 2 x 2 max pooling (stride 2, floor) of an h x w image of c channels on a
-- pair stream: (h div 2) x (w div 2) pixels, one per beat. A pair in an even
-- row leaves its maximum in a row of registers (w / 2 * c values), the one
-- below it completes the cell. @w@ must be even. One beat per cycle.
maxPoolPair
  :: forall h w c a dom.
     (HiddenClockResetEnable dom, KnownNat h, KnownNat w, KnownNat c, 1 <= h, 2 <= w, 1 <= Div w 2, NFDataX a, Num a, Ord a)
  => Block dom (Vec (2 * c) a) (Vec c a)
maxPoolPair (inp, rdy) = unbundle (mealy step s0 (bundle (inp, rdy)))
  where
    s0 :: (Vec (Div w 2) (Vec c a), Index h, Index (Div w 2), Maybe (Vec c a))
    s0 = (repeat (repeat 0), 0, 0, Nothing)

    step (row, y, x, o) (i, r) = ((row', y', x', o'), (o, up))
      where
        up = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (row', y', x', o') = case i of
          Just v | up ->
            let (left, right) = splitAt (SNat @c) v :: (Vec c a, Vec c a)
                m = zipWith max left right
                lower = testBit (fromEnum y) 0
                (yN, xN)
                  | x /= maxBound = (y, x + 1)
                  | y /= maxBound = (y + 1, 0)
                  | otherwise = (0, 0)
             in if lower
                  then (row, yN, xN, Just (zipWith max (row !! x) m))
                  else (replace x m row, yN, xN, kept)
          _ -> (row, y, x, kept)
