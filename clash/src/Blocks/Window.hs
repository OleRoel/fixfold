-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | Image streams for CNNs: the sliding window of a
-- convolution and max pooling.
--
-- An image stream carries one pixel per beat, all @c@ channels of it
-- (@Vec c a@), in raster order (row 0 left to right, then row 1, ...),
-- @h@ rows of @w@ pixels per image, images back to back.
--
-- A convolution (square kernel @k@, stride 1, no padding) is
-- @slidingWindow \@k \@h \@w \@c |> dense ... |> actS ... |> collect ...@: the window
-- block turns the image into one beat per output pixel holding the k x k x c
-- inputs of that pixel, and the folded dense layer ('Blocks.Dense') applies
-- the same weights to every beat. Window order: element @(i * k + j) * c + ch@
-- is channel @ch@ of the pixel at row offset @i@, column offset @j@ (position
-- major, channel minor); the generator orders the weight ROM to match.
module Blocks.Window
  ( slidingWindow
  , slidingWindowCrop
  , pad
  , maxPool
  , collect
  ) where

import Clash.Prelude
import Data.Maybe (isJust, isNothing)

import Blocks.Stream (Block)

-- | Sliding k x k window over an h x w image of c channels: one output beat
-- per output pixel ((h-k+1) x (w-k+1) per image, raster order).
--
-- Line buffer in block RAM: one word per column x holds the pixels of
-- column x in the k-1 rows above the current one (newest row first). When
-- the pixel (y, x) is taken, its column (the pixel and the word of x) is
-- shifted into k x k window registers and written back without its oldest
-- row; the RAM reads the column of the next pixel a cycle ahead (its
-- address is the column position, which only moves when a pixel is
-- taken). After the pixel (y, x) the window of output pixel (y-k+1, x-k+1)
-- is complete when y >= k-1 and x >= k-1. Border pixels only fill the
-- buffers. One pixel per cycle; ready to upstream is low only while an
-- output beat waits to be taken. Registers: k * k * c values (and the
-- output beat); block RAM: w words of (k-1) * c values.
slidingWindow
  :: forall k h w c a dom.
     (HiddenClockResetEnable dom, KnownNat k, KnownNat h, KnownNat w, KnownNat c, 1 <= k, 1 <= h, 1 <= w, k <= h, k <= w, NFDataX a, Num a)
  => Block dom (Vec c a) (Vec (k * k * c) a)
slidingWindow = slidingWindowCrop @k @h @w @c @(h + 1 - k) @(w + 1 - k) @a

-- | 'slidingWindow' that emits only the windows of the output pixels (y, x)
-- with y < ho and x < wo (the top-left ho x wo of the (h-k+1) x (w-k+1)
-- outputs). The generator uses it where later layers do not need the last
-- rows or columns (max pooling with floor): those pixels are not computed,
-- so nothing still runs after the network's last output ('Blocks.Avalon'
-- starts the next inference then, and its CYCLES must not depend on
-- when). The rest of the image is still consumed, one pixel per cycle.
slidingWindowCrop
  :: forall k h w c ho wo a dom.
     ( HiddenClockResetEnable dom, KnownNat k, KnownNat h, KnownNat w, KnownNat c, KnownNat ho, KnownNat wo
     , 1 <= k, 1 <= h, 1 <= w, k <= h, k <= w, 1 <= ho, 1 <= wo, ho + k <= h + 1, wo + k <= w + 1
     , NFDataX a, Num a )
  => Block dom (Vec c a) (Vec (k * k * c) a)
slidingWindowCrop (inp, rdy) = (out, up)
  where
    -- column x of the k-1 rows above, newest row first
    line :: Signal dom (Vec (k - 1) (Vec c a))
    line = blockRam (repeat (repeat (repeat 0)) :: Vec w (Vec (k - 1) (Vec c a))) rdAddr wr
    (out, up, rdAddr, wr) = unbundle (mealy step s0 (bundle (inp, rdy, line)))

    -- window columns, the newest at index 0; element i of a column is the
    -- pixel i rows above the newest row
    s0 :: (Vec k (Vec k (Vec c a)), Index h, Index w, Maybe (Vec (k * k * c) a))
    s0 = (repeat (repeat (repeat 0)), 0, 0, Nothing)

    step (cols, y, x, o) (i, r, above) = ((cols', y', x', o'), (o, room, x', wrOp))
      where
        room = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (cols', y', x', o', wrOp) = case i of
          Just v | room ->
            let col = v :> above
                colsN = col +>> cols
                k1 = natToNum @k - 1 :: Int
                full = fromEnum y >= k1 && fromEnum x >= k1
                       && fromEnum y - k1 < natToNum @ho && fromEnum x - k1 < natToNum @wo
                -- window element (i, j): the pixel (k-1-i) rows and (k-1-j) columns back
                win = concat (concat (map (\ii -> map (\jj -> (colsN !! (k1 - fromEnum jj)) !! (k1 - fromEnum ii)) indicesI) (indicesI @k)))
                (yN, xN)
                  | x /= maxBound = (y, x + 1)
                  | y /= maxBound = (y + 1, 0)
                  | otherwise = (0, 0)
             in (colsN, yN, xN, if full then Just win else kept, Just (x, init col))
          _ -> (cols, y, x, kept, Nothing)

-- | Zero padding: an h x w image of c channels becomes (h+2p) x (w+2p),
-- with p rows / columns of zero pixels on every side (ONNX Conv pads
-- [p, p, p, p]); a convolution with padding is @pad |> slidingWindow@ on the
-- larger image. Border pixels are made up here without taking an input
-- beat, the others pass through in raster order. An image starts (its top
-- border) only once its first input beat is offered, so the timing of every
-- image is the same whatever the source did before. One pixel per cycle, so
-- the stream gets (h+2p)(w+2p) beats instead of h w; registers: the position
-- and one output beat.
pad
  :: forall p h w c a dom.
     (HiddenClockResetEnable dom, KnownNat p, KnownNat h, KnownNat w, KnownNat c, 1 <= h, 1 <= w, NFDataX a, Num a)
  => Block dom (Vec c a) (Vec c a)
pad (inp, rdy) = (out, up)
  where
    (out, up) = unbundle (mealy step s0 (bundle (inp, rdy)))

    s0 :: (Index (h + 2 * p), Index (w + 2 * p), Maybe (Vec c a))
    s0 = (0, 0, Nothing)

    pp = natToNum @p :: Int

    step (y, x, o) (i, r) = ((y', x', o'), (o, room && inside))
      where
        room = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (yi, xi) = (fromEnum y, fromEnum x)
        inside = yi >= pp && yi < pp + natToNum @h && xi >= pp && xi < pp + natToNum @w
        next
          | x /= maxBound = (y, x + 1)
          | y /= maxBound = (y + 1, 0)
          | otherwise = (0, 0)
        -- an image starts only when its first input beat is there, so the
        -- top border is not sent ahead while the source is idle
        waiting = y == 0 && x == 0 && isNothing i
        (y', x', o')
          | room && not inside && not waiting = let (yN, xN) = next in (yN, xN, Just (repeat 0))
          | room, Just v <- i = let (yN, xN) = next in (yN, xN, Just v)
          | otherwise = (y, x, kept)

-- | k x k max pooling with stride k, no padding, floor: an h x w image of c
-- channels becomes (h div k) x (w div k); pixels of the last rows / columns
-- that do not fill a cell are dropped. A row of partial maxima (one per
-- output column) holds the cells of the current output row. One pixel per
-- cycle; registers: (w div k) * c values.
maxPool
  :: forall k h w c a dom.
     (HiddenClockResetEnable dom, KnownNat k, KnownNat h, KnownNat w, KnownNat c, 1 <= k, 1 <= h, 1 <= w, k <= h, k <= w, NFDataX a, Num a, Ord a)
  => Block dom (Vec c a) (Vec c a)
maxPool (inp, rdy) = unbundle (mealy step s0 (bundle (inp, rdy)))
  where
    s0 :: (Vec (Div w k) (Vec c a), Index h, Index w, Maybe (Vec c a))
    s0 = (repeat (repeat 0), 0, 0, Nothing)

    kk = natToNum @k :: Int

    step (row, y, x, o) (i, r) = ((row', y', x', o'), (o, up))
      where
        up = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (row', y', x', o') = case i of
          Just v | up ->
            let (yi, xi) = (fromEnum y, fromEnum x)
                inside = yi < (natToNum @h `div` kk) * kk && xi < (natToNum @w `div` kk) * kk
                px = xi `div` kk
                firstOfCell = yi `mod` kk == 0 && xi `mod` kk == 0
                lastOfCell = yi `mod` kk == kk - 1 && xi `mod` kk == kk - 1
                m = if firstOfCell then v else zipWith max (row !! px) v
                (yN, xN)
                  | x /= maxBound = (y, x + 1)
                  | y /= maxBound = (y + 1, 0)
                  | otherwise = (0, 0)
             in if inside
                  then (replace px m row, yN, xN, if lastOfCell then Just m else kept)
                  else (row, yN, xN, kept)
          _ -> (row, y, x, kept)

-- | Width adapter: n beats of p elements become one beat of n * p (the first
-- beat's elements first), e.g. the nf groups of pe output channels of a
-- folded dense layer back into one pixel of all channels. One beat per
-- cycle; ready to upstream is low only while a full beat waits to be taken.
collect
  :: forall n p a dom.
     (HiddenClockResetEnable dom, KnownNat n, KnownNat p, 1 <= n, NFDataX a, Default a)
  => Block dom (Vec p a) (Vec (n * p) a)
collect (inp, rdy) = unbundle (mealy step s0 (bundle (inp, rdy)))
  where
    s0 :: (Vec n (Vec p a), Index n, Maybe (Vec (n * p) a))
    s0 = (repeat (repeat def), 0, Nothing)

    step (buf, cnt, o) (i, r) = ((buf', cnt', o'), (o, up))
      where
        up = isNothing o || r
        kept = if isJust o && r then Nothing else o
        (buf', cnt', o') = case i of
          Just v | up ->
            let b = replace cnt v buf
             in if cnt == maxBound then (b, 0, Just (concat b)) else (b, cnt + 1, kept)
          _ -> (buf, cnt, kept)
