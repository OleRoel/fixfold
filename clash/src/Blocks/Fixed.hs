-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}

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

-- | Add one product to the accumulator ('addProd' after 'mulProd').
mulAcc :: KnownNat b => Acc -> Signed b -> Signed b -> Acc
mulAcc acc x w = addProd acc (mulProd x w)
