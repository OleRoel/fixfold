-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}

-- | Fixed-point arithmetic, bit-exact with the reference model
-- ('Gen.Quant.forwardNet') and the C target (docs/formats.md, section 1):
--
-- > acc    = (bias << f) + sum_i x[i] * w[o][i]      (exact, 48 bit)
-- > result = saturate16 (acc >> f)                   (arithmetic shift = floor)
-- > result = activation result
--
-- All values are signed 16 bit with @f@ fractional bits (Q(16-f).f).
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

-- | Clamp to the 16-bit range.
saturate :: Acc -> Value
saturate a
  | a > resize (maxBound :: Value) = maxBound
  | a < resize (minBound :: Value) = minBound
  | otherwise = resize a

-- | Accumulator (2f fractional bits) back to a value (f fractional bits):
-- shift right by f, rounding down, then saturate.
rescale :: forall f. KnownNat f => Acc -> Value
rescale a = saturate (a `shiftR` natToNum @f)

-- | A bias as the accumulator's start value (shifted to 2f fractional bits).
biasAcc :: forall f. KnownNat f => Value -> Acc
biasAcc b = resize b `shiftL` natToNum @f

-- | A full-precision product of two values (2f fractional bits).
type Prod = Signed 32

mulProd :: Value -> Value -> Prod
mulProd = mul

-- | Add a product, or a sum of products (any width up to 48 bits).
addProd :: KnownNat m => Acc -> Signed m -> Acc
addProd acc p = acc + resize p

-- | Add one product to the accumulator ('addProd' after 'mulProd').
mulAcc :: Acc -> Value -> Value -> Acc
mulAcc acc x w = addProd acc (mulProd x w)
