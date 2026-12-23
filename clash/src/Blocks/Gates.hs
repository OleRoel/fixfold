-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE UndecidableInstances #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | Logic gate networks (docs/formats.md, section 6). Values are bits, so
-- 'Blocks.Window' (padding, sliding window, max pooling = OR) works on them
-- unchanged; this module adds what stands in for the multipliers:
--
-- > mapS (planes ts) |> pad |> slidingWindow |> mapS (kernels ks) |> maxPool |> ... |> bitLinear
module Blocks.Gates
  ( Gate
  , Kernel
  , planes
  , kernels
  , kernelsWide
  , Tree
  , bitLinear
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)

import Blocks.Fixed (Value)
import Blocks.Rom (Rom)
import Blocks.Stream (Block)

-- | Truth table of a two-input gate: the output for (a, b) is bit 2a + b.
type Gate = BitVector 4

-- | A tree of 7 gates on 8 of the m bits of a window: the leaves, then the
-- gates level by level. @Index m@ rules out a wire from outside the window.
type Kernel m = (Vec 8 (Index m), Vec 4 Gate, Vec 2 Gate, Gate)

-- | A pixel as bit planes: plane i is (pixel >= threshold i).
-- n pixels per beat give their planes one pixel after the other.
planes :: Vec p (Unsigned 8) -> Vec n (Unsigned 8) -> Vec (n * p) Bit
planes ts = concatMap (\px -> map (\t -> boolToBit (px >= t)) ts)

gate :: Gate -> Bit -> Bit -> Bit
gate t a b = t ! (bitCoerce (a, b) :: Index 4)

kernel :: KnownNat m => Vec m Bit -> Kernel m -> Bit
kernel xs (leaves, g4, g2, g1) = head (level (singleton g1) (level g2 (level g4 (map (xs !!) leaves))))
  where
    level :: KnownNat n => Vec n Gate -> Vec (n * 2) Bit -> Vec n Bit
    level gs v = zipWith (\t p -> gate t (p !! (0 :: Index 2)) (p !! (1 :: Index 2))) gs (unconcat d2 v)

-- | All kernels on one window, combinational.
kernels :: KnownNat m => Vec o (Kernel m) -> Vec m Bit -> Vec o Bit
kernels ks xs = map (kernel xs) ks

-- | 'kernels' on the n windows of a beat ('Blocks.Wide.windowWide').
kernelsWide :: forall n o m. (KnownNat n, KnownNat m) => Vec o (Kernel m) -> Vec (n * m) Bit -> Vec (n * o) Bit
kernelsWide ks = concatMap (kernels ks) . unconcat (SNat @m)

-- | Sum of 2^d values as an adder tree, one bit wider per level.
class KnownNat d => Tree d where
  tree :: KnownNat w => Vec (2 ^ d) (Signed w) -> Signed (w + d)

instance {-# OVERLAPPING #-} Tree 0 where
  tree = head

instance (KnownNat d, 1 <= d, Tree (d - 1), (2 ^ (d - 1) + 2 ^ (d - 1)) ~ (2 ^ d)) => Tree d where
  tree xs = resize (add (tree @(d - 1) a) (tree @(d - 1) b))
    where
      (a, b) = splitAt (SNat @(2 ^ (d - 1))) xs

-- | The linear layer on bits: output k = saturate16 (bias k + the sum of the
-- weights whose bit is set). No multipliers.
--
-- A vector is p beats of s * 2^d bits (one pixel, all channels). Each beat
-- takes s cycles, 2^d bits per cycle; the ROM has one word per cycle, word
-- q * s + t with the weights of the bits t * 2^d .. of beat q, output-major.
-- a: bits of the sums (the generator gives a width no partial sum leaves).
-- The next vector's last beat waits while an output is not taken.
bitLinear
  :: forall p s d o w a dom.
     ( HiddenClockResetEnable dom, KnownNat p, KnownNat s, KnownNat o, KnownNat w, KnownNat a
     , 1 <= p, 1 <= s, 1 <= p * s, 1 <= o, Tree d, w + d <= a )
  => Rom dom (p * s) (Vec (o * 2 ^ d) (Signed w)) -> Vec o (Signed a)
  -> Block dom (Vec (s * 2 ^ d) Bit) (Vec o Value)
bitLinear weights bias (inp, rdy) = (out, up)
  where
    busy, up, accept, owed, take', lastPos :: Signal dom Bool
    busy = register False (accept .||. (busy .&&. turn ./=. pure maxBound))
    lastPos = pos .==. pure maxBound
    take' = (isJust <$> out) .&&. rdy
    up = (not <$> busy .||. turn .==. pure maxBound) .&&. (not <$> (lastPos .&&. owed .&&. (not <$> take')))
    accept = up .&&. (isJust <$> inp)
    -- an output is on its way or waiting
    owed = register False (mux (accept .&&. lastPos) (pure True) (mux take' (pure False) owed))
    pos = regEn (0 :: Index p) accept (satSucc SatWrap <$> pos)
    turn = register (0 :: Index s) (mux accept 0 (mux busy (satSucc SatWrap <$> turn) turn))
    addr = regEn (0 :: Index (p * s)) busy (satSucc SatWrap <$> addr)
    beat = delay (repeat (repeat 0)) (mux accept (unconcat (SNat @(2 ^ d)) . fromMaybe (repeat 0) <$> inp) ((`rotateLeftS` d1) <$> beat))
             :: Signal dom (Vec s (Vec (2 ^ d) Bit))

    -- cycle t: address, t + 1: ROM word, t + 2: registered, t + 3: weights of the set bits, t + 4: sums
    word = delay (repeat 0) (weights addr)
    bits = delay (repeat 0) (delay (repeat 0) ((!! (0 :: Index s)) <$> beat))
    chosen = delay (repeat (repeat 0)) (pick <$> bits <*> word) :: Signal dom (Vec o (Vec (2 ^ d) (Signed w)))
    pick b = map (zipWith (\x v -> if x == high then v else 0) b) . unconcat (SNat @(2 ^ d))
    sums = delay (repeat 0) (map (resize . tree @d) <$> chosen) :: Signal dom (Vec o (Signed a))
    after4 = register False . register False . register False . register False
    acc = delay (repeat 0) (step <$> after4 busy <*> after4 (addr .==. 0) <*> sums <*> acc)
    step v new s old
      | not v = old
      | new = zipWith (+) bias s
      | otherwise = zipWith (+) old s
    done = register False (after4 (busy .&&. addr .==. pure maxBound))

    out = register Nothing (mux done (Just . map sat16 <$> acc) (mux take' (pure Nothing) out))

sat16 :: forall a. KnownNat a => Signed a -> Value
sat16 v
  | v' > 32767 = maxBound
  | v' < -32768 = minBound
  | otherwise = resize v
  where
    v' = resize v :: Signed (a + 17)
