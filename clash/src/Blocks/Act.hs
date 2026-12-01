-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | Elementwise activations (docs/formats.md, section 1), and the stream
-- block that applies one to every element of a beat.
module Blocks.Act
  ( relu
  , leakyRelu
  , lutAct
  , actS
  ) where

import Clash.Prelude

import Blocks.Fixed (Value)
import Blocks.Stream (Block, mapS)

relu :: Value -> Value
relu = max 0

-- | LeakyReLU with slope 2^-k: negative values shifted right by k (floor).
leakyRelu :: forall k. KnownNat k => Value -> Value
leakyRelu x
  | x < 0 = x `shiftR` natToNum @k
  | otherwise = x

-- | A table activation (Sigmoid, Tanh; fixfold Gen.Quant.actTable): x
-- (f fractional bits) clamped to [-8, 8), then the entry of (x + 8) in steps
-- of 1/64. Combinational: a ROM of 1024 values per element.
lutAct :: forall f. KnownNat f => Vec 1024 Value -> Value -> Value
lutAct tbl x = tbl !! i
  where
    f = natToNum @f :: Int
    one = 1 `shiftL` f :: Signed 22
    off = max 0 (min (16 * one - 1) (resize x + 8 * one))
    sh = if f >= 6 then off `shiftR` (f - 6) else off `shiftL` (6 - f)
    i = bitCoerce (resize (bitCoerce sh :: Unsigned 22) :: Unsigned 10) :: Index 1024

-- | Apply an activation to all p elements of every beat. Combinational.
actS :: (Value -> Value) -> Block dom (Vec p Value) (Vec p Value)
actS f = mapS (map f)
