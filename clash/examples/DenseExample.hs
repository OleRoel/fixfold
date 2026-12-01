-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE NoImplicitPrelude #-}

-- | Synthesis check of the dense block with ROMs from files: an 8 -> 4 layer
-- (input in 4 beats of 2, one input per cycle, 2 MACs, 2 groups) followed by ReLU and a skid.
-- Weights: DenseExample.weights (16 words of 2), biases: DenseExample.biases.
-- `make example-vhdl` compiles it.
module DenseExample (topEntity) where

import Clash.Prelude

import Blocks.Act (actS, relu)
import Blocks.Dense (dense)
import Blocks.Domain (Dom100)
import Blocks.Fixed (Value)
import Blocks.Rom (blobRom, loadRom)
import Blocks.Stream (Block, skid, (|>))

topEntity
  :: Clock Dom100 -> Reset Dom100 -> Enable Dom100
  -> Signal Dom100 (Maybe (Vec 2 Value)) -- ^ input stream: 4 beats per vector
  -> Signal Dom100 Bool                  -- ^ ready from downstream
  -> (Signal Dom100 (Maybe (Vec 2 Value)), Signal Dom100 Bool)
topEntity = exposeClockResetEnable (curry net)
  where
    net :: HiddenClockResetEnable Dom100 => Block Dom100 (Vec 2 Value) (Vec 2 Value)
    net =
      dense @8 @4 @2 @1 @2 @2
        (blobRom $(loadRom 2 "DenseExample.weights"))
        (blobRom $(loadRom 2 "DenseExample.biases"))
        |> actS relu
        |> skid
{-# NOINLINE topEntity #-}
{-# ANN topEntity
  (Synthesize
    { t_name = "dense_example"
    , t_inputs = [PortName "clk", PortName "rst", PortName "en", PortName "in_data", PortName "out_ready"]
    , t_output = PortProduct "" [PortName "out_data", PortName "in_ready"]
    }) #-}
