-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | Several pixels per beat: the front of a CNN whose input would otherwise
-- take h * w cycles per image (one pixel per beat, 'Blocks.Window').
--
-- A wide stream carries an h x w image as h * w / p beats of p neighbouring
-- pixels of a row, the leftmost first (p divides w). The generator builds, for
-- p = 2 or 4 and a first convolution without padding in front of a 2 x 2 max
-- pooling,
--
-- > windowWide |> lanes (dense ... |> actS ... |> collect ...) |> maxPoolWide [|> narrow]
--
-- The windows of a beat are output pixels p*j .. p*j + p-1, so a beat always
-- covers the upper or lower halves of p / 2 pooling cells. The pooling puts
-- out p / 2 pixels per beat, in every other row only, and 'narrow' (p > 2)
-- spreads them to one pixel per beat: on average there is less than one per
-- cycle up to p = 4. The blocks behind it are those of a one-pixel stream.
module Blocks.Wide
  ( windowWide
  , padWide
  , lanes
  , maxPoolWide
  , narrow
  ) where

import Clash.Prelude
import Data.Maybe (isJust, isNothing)

import Blocks.Stream (Block)

-- | 'Blocks.Window.slidingWindowCrop' on a wide stream: the windows of the
-- top-left ho x wo output pixels, p per beat (each k * k * c values in the order
-- of 'Blocks.Window'). @p@ must divide @w@ and @wo@ (the generator checks; the
-- types do not). One beat per cycle.
--
-- As there, the line buffer is block RAM, one word per input beat of a row:
-- w / p words of p (k-1) c values. Registers: the last columns of k * c
-- values (the current beat's and those of the lag before) and the output beat.
windowWide
  :: forall p k h w c ho wo a dom.
     ( HiddenClockResetEnable dom, KnownNat p, KnownNat k, KnownNat h, KnownNat w, KnownNat c, KnownNat ho, KnownNat wo
     , 1 <= p, 1 <= k, 1 <= h, 1 <= Div w p, NFDataX a, Num a )
  => Block dom (Vec (p * c) a) (Vec (p * (k * k * c)) a)
windowWide (inp, rdy) = (out, up)
  where
    -- the beat's columns of the k-1 rows above, newest row first
    line :: Signal dom (Vec p (Vec (k - 1) (Vec c a)))
    line = blockRam (repeat (repeat (repeat (repeat 0))) :: Vec (Div w p) (Vec p (Vec (k - 1) (Vec c a)))) rdAddr wr
    (out, up, rdAddr, wr) = unbundle (mealy step s0 (bundle (inp, rdy, line)))

    -- columns, newest first (a few more than any lag needs: never read, so no hardware)
    s0 :: (Vec (p + p + k) (Vec k (Vec c a)), Index h, Index (Div w p), Maybe (Vec (p * (k * k * c)) a))
    s0 = (repeat (repeat (repeat 0)), 0, 0, Nothing)

    pI = natToNum @p :: Int
    k1 = natToNum @k - 1 :: Int
    lag = (k1 + pI - 1) `div` pI
    -- the newest column of the beat's rightmost window is this many columns back
    back = pI * lag - k1

    step (cols, y, x, o) (i, r, above) = ((cols', y', x', o'), (o, room, x', wrOp))
      where
        room = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (cols', y', x', o', wrOp) = case i of
          Just v | room ->
            let new = zipWith (\px ab -> px :> ab) (unconcat (SNat @c) v) above :: Vec p (Vec k (Vec c a))
                colsN = foldl (\cs col -> col +>> cs) cols new
                xo = fromEnum x - lag
                full = fromEnum y >= k1 && xo >= 0
                       && fromEnum y - k1 < natToNum @ho && pI * xo < natToNum @wo
                win :: Index p -> Vec (k * k * c) a
                win l = concat (concat (map (\ii -> map (\jj -> (colsN !! (back + (pI - 1 - fromEnum l) + k1 - fromEnum jj)) !! (k1 - fromEnum ii)) indicesI) (indicesI @k)))
                (yN, xN)
                  | x /= maxBound = (y, x + 1)
                  | y /= maxBound = (y + 1, 0)
                  | otherwise = (0, 0)
             in (colsN, yN, xN, if full then Just (concat (map win indicesI)) else kept, Just (x, map init new))
          _ -> (cols, y, x, kept, Nothing)

-- | 'Blocks.Window.pad' on a wide stream: z rows / columns of zeros around an
-- h x w image, p pixels per beat, 2 z <= p. The image moves z pixels to the right
-- within its beats, so a row gets one beat more: (h + 2z) rows of w + p pixels,
-- of which the last p - 2z columns are extra zeros (crop them: 'windowWide'
-- with @ho = h@, @wo = w@ for a (2z+1) x (2z+1) kernel). (h + 2z) (w / p + 1)
-- beats per image, one per cycle. An image starts once its first beat is offered.
padWide
  :: forall p z h w c a dom.
     ( HiddenClockResetEnable dom, KnownNat p, KnownNat z, KnownNat h, KnownNat w, KnownNat c
     , 1 <= p, 1 <= h, 1 <= Div w p, 2 * z <= p, NFDataX a, Num a )
  => Block dom (Vec (p * c) a) (Vec (p * c) a)
padWide (inp, rdy) = (out, up)
  where
    (out, up) = unbundle (mealy step s0 (bundle (inp, rdy)))

    -- row, beat, the last z pixels of the beat before, output
    s0 :: (Index (h + 2 * z), Index (Div w p + 1), Vec z (Vec c a), Maybe (Vec (p * c) a))
    s0 = (0, 0, repeat (repeat 0), Nothing)

    zI = natToNum @z :: Int

    step (y, b, carry, o) (i, r) = ((y', b', carry', o'), (o, room && needs))
      where
        room = isNothing o || r
        kept = if isJust o && r then Nothing else o
        inRow = fromEnum y >= zI && fromEnum y < zI + natToNum @h
        needs = inRow && b /= maxBound
        waiting = y == 0 && b == 0 && isNothing i
        go = room && (if needs then isJust i else not waiting)
        pixels = case i of
          Just v | needs -> unconcat (SNat @c) v
          _ -> repeat (repeat 0) :: Vec p (Vec c a)
        (beat, rest) = splitAt (SNat @p) (carry ++ pixels) :: (Vec p (Vec c a), Vec z (Vec c a))
        (y', b', carry', o')
          | not go = (y, b, carry, kept)
          | b /= maxBound = (y, b + 1, rest, Just (concat beat))
          | y /= maxBound = (y + 1, 0, rest, Just (concat beat))
          | otherwise = (0, 0, rest, Just (concat beat))

-- | p copies of a block side by side, one per p-th of the beat. The copies
-- run in lockstep: all get a beat and the same ready in the same cycle, and
-- the timing of the blocks never depends on the data, so their valid and
-- ready signals are always equal (the first copy's are used).
lanes
  :: forall p n m a b dom. (KnownNat p, KnownNat n, 1 <= p)
  => Block dom (Vec n a) (Vec m b) -> Block dom (Vec (p * n) a) (Vec (p * m) b)
lanes blk (i, rdy) = (join' <$> bundle outs, ups !! (0 :: Int))
  where
    ins = map (\l -> fmap (\v -> unconcat (SNat @n) v !! l) <$> i) (indicesI @p)
    (outs, ups) = unzip (map (\l -> blk (l, rdy)) ins)
    join' :: Vec p (Maybe (Vec m b)) -> Maybe (Vec (p * m) b)
    join' os = if isJust (os !! (0 :: Int)) then Just (concat (map val os)) else Nothing
    val o = case o of
      Just v -> v
      Nothing -> errorX "Blocks.Wide.lanes: copies out of step"

-- | 2 x 2 max pooling (stride 2, floor) of an h x w image of c channels on a
-- wide stream of 2 m pixels per beat: (h div 2) x (w div 2) pixels, m per beat.
-- A beat in an even row leaves its maxima in a row of registers (w / 2 * c
-- values), the one below it completes the cells. 2 m must divide @w@. One
-- beat per cycle.
maxPoolWide
  :: forall m h w c a dom.
     ( HiddenClockResetEnable dom, KnownNat m, KnownNat h, KnownNat w, KnownNat c
     , 1 <= m, 1 <= h, 1 <= Div w (2 * m), NFDataX a, Num a, Ord a )
  => Block dom (Vec (m * (2 * c)) a) (Vec (m * c) a)
maxPoolWide (inp, rdy) = unbundle (mealy step s0 (bundle (inp, rdy)))
  where
    s0 :: (Vec (Div w (2 * m)) (Vec (m * c) a), Index h, Index (Div w (2 * m)), Maybe (Vec (m * c) a))
    s0 = (repeat (repeat 0), 0, 0, Nothing)

    cell :: Vec (2 * c) a -> Vec c a
    cell v = let (left, right) = splitAt (SNat @c) v :: (Vec c a, Vec c a) in zipWith max left right

    step (row, y, x, o) (i, r) = ((row', y', x', o'), (o, up))
      where
        up = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (row', y', x', o') = case i of
          Just v | up ->
            let mx = concat (map cell (unconcat (SNat @(2 * c)) v)) :: Vec (m * c) a
                lower = testBit (fromEnum y) 0
                (yN, xN)
                  | x /= maxBound = (y, x + 1)
                  | y /= maxBound = (y + 1, 0)
                  | otherwise = (0, 0)
             in if lower
                  then (row, yN, xN, Just (zipWith max (row !! x) mx))
                  else (replace x mx row, yN, xN, kept)
          _ -> (row, y, x, kept)

-- | Beats of m pixels to beats of one pixel (c values), through a queue of d
-- wide beats, so that a burst at the input does not stop the producer at once.
-- Data and both handshakes come from registers.
narrow
  :: forall d m c a dom.
     (HiddenClockResetEnable dom, KnownNat d, KnownNat m, KnownNat c, 1 <= d, 1 <= m, NFDataX a, Num a)
  => Block dom (Vec (m * c) a) (Vec c a)
narrow (inp, rdy) = unbundle (moore step out s0 (bundle (inp, rdy)))
  where
    -- queue (head first), beats in it, pixel of the head on the bus
    s0 :: (Vec d (Vec m (Vec c a)), Index (d + 1), Index m)
    s0 = (repeat (repeat (repeat 0)), 0, 0)

    out (q, n, l) = (if n == 0 then Nothing else Just ((q !! (0 :: Int)) !! l), n /= maxBound)

    step (q, n, l) (i, r) = (q2, n2, l')
      where
        taken = n /= 0 && r
        done = taken && l == maxBound
        l' | done = 0
           | taken = l + 1
           | otherwise = l
        (q1, n1) = if done then (q <<+ repeat (repeat 0), n - 1) else (q, n)
        (q2, n2) = case i of
          Just v | n /= maxBound -> (replace n1 (unconcat (SNat @c) v) q1, n1 + 1)
          _ -> (q1, n1)
