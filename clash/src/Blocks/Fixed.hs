-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | Fixed-point arithmetic, bit-exact with the reference model
-- ('Gen.Quant.forwardNet') and the C target (docs/formats.md, section 1):
--
-- > acc    = (bias << f) + sum_i x[i] * w[o][i]      (exact, 48 bit)
-- > result = saturateB (acc >> f)                    (arithmetic shift = floor)
-- > result = activation result
--
-- Values are signed B bit with @f@ fractional bits (Q(B-f).f): 'Value' (16
-- bit) by default; the functions take any width (@Signed b@, b <= 16).
module Blocks.Fixed
  ( Value
  , Acc
  , Prod
  , saturate
  , rescale
  , biasAcc
  , mulAcc
  , mulProd
  , addProd
  , Shifted
  , shift2
  , sumShift2
  ) where

import Clash.Prelude

-- | Activations, weights and biases.
type Value = Signed 16

-- | Accumulator, with 2f fractional bits. 48 bit: exact for a bias and up to
-- 2^16 products of two 16-bit values (inputs per output).
type Acc = Signed 48

-- | Clamp to the range of @Signed b@.
saturate :: forall b. KnownNat b => Acc -> Signed b
saturate a
  | a > resize (maxBound :: Signed b) = maxBound
  | a < resize (minBound :: Signed b) = minBound
  | otherwise = resize a

-- | Accumulator (2f fractional bits) back to a value (f fractional bits):
-- shift right by f, rounding down, then saturate to b bits.
rescale :: forall f b. (KnownNat f, KnownNat b) => Acc -> Signed b
rescale a = saturate (a `shiftR` natToNum @f)

-- | A bias as the accumulator's start value (shifted to 2f fractional bits).
biasAcc :: forall f b. (KnownNat f, KnownNat b) => Signed b -> Acc
biasAcc b = resize b `shiftL` natToNum @f

-- | A full-precision product of two 16-bit values (2f fractional bits).
type Prod = Signed 32

-- | The product of two b-bit values, 2b bits (exact).
mulProd :: (KnownNat b) => Signed b -> Signed b -> Signed (b + b)
mulProd = mul

-- | Add a product, or a sum of products (any width up to 48 bits).
addProd :: KnownNat m => Acc -> Signed m -> Acc
addProd acc p = acc + resize p

-- | The product of an input and a weight t1 + t2, each term 0 or +-2^j: the sum of
-- the first component and, if set, 1 ('sumShift2' adds it: one adder per product
-- although both terms can be negative).
type Shifted bi = (Signed (bi + bi), Bool)

-- | An input times a weight given as two shift codes of c bits, the first in the
-- upper half: 0 for 0, j + 1 for 2^j, -(j + 1) for -2^j (as 'Blocks.Grouped.Pow2').
-- Two shifts and an adder. The weight must fit bi bits.
shift2 :: forall c bi. (KnownNat c, KnownNat bi, 1 <= c) => Signed bi -> Signed (c + c) -> Shifted bi
shift2 x w = (p1 + p2 + (if n1 then 1 else 0), n2)
  where
    (c1, c2) = bitCoerce w :: (Signed c, Signed c)
    (p1, n1) = term c1
    (p2, n2) = term c2
    -- the input shifted, for a negative term inverted (-p = complement p + 1)
    term :: Signed c -> (Signed (bi + bi), Bool)
    term k = (if neg then complement p else p, neg)
      where
        neg = k < 0
        m = bitCoerce (if neg then negate k else k) :: Unsigned c
        -- j = m - 1 < 2^(c-1); m = 0: nothing
        j = resize (m - 1) :: Unsigned (c - 1)
        p = if m == 0 then 0 else map (\i -> resize x `shiftL` fromEnum i) (indicesI @(2 ^ (c - 1))) !! j

-- | The sum of s products by 'shift2'.
sumShift2 :: forall s bi. (KnownNat s, KnownNat bi, 1 <= s, 1 <= bi) => Vec s (Shifted bi) -> Signed (bi + bi + s - 1)
sumShift2 ps = sum (map (resize . fst) ps) + sum (map (\p -> if snd p then 1 else 0) ps)

-- | Add one product to the accumulator ('addProd' after 'mulProd').
mulAcc :: KnownNat b => Acc -> Signed b -> Signed b -> Acc
mulAcc acc x w = addProd acc (mulProd x w)
