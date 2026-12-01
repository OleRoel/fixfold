-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE NoImplicitPrelude #-}

-- | Synthesis check of the CNN blocks: a 3x3 convolution on a 6x6 image of 2
-- channels -> 4 channels (window of 18 inputs, dense in 6 slices of 3, 2
-- groups of 2 channels), ReLU, collect, 2x2 max pooling, skid.
-- Weights: ConvExample.weights (12 words of 6), biases: ConvExample.biases.
-- `make example-vhdl` compiles it.
module ConvExample (topEntity) where

import Clash.Prelude

import Blocks.Act (actS, relu)
import Blocks.Dense (dense)
import Blocks.Domain (Dom100)
import Blocks.Fixed (Value)
import Blocks.Rom (blobRom, loadRom)
import Blocks.Stream (Block, skid, (|>))
import Blocks.Window (collect, maxPool, slidingWindow)

topEntity
  :: Clock Dom100 -> Reset Dom100 -> Enable Dom100
  -> Signal Dom100 (Maybe (Vec 2 Value)) -- ^ input stream: one pixel (2 channels) per beat, raster order
  -> Signal Dom100 Bool                  -- ^ ready from downstream
  -> (Signal Dom100 (Maybe (Vec 4 Value)), Signal Dom100 Bool)
topEntity = exposeClockResetEnable (curry net)
  where
    net :: HiddenClockResetEnable Dom100 => Block Dom100 (Vec 2 Value) (Vec 4 Value)
    net =
      slidingWindow @3 @6 @6 @2
        |> dense @8 @1 @6 @3 @2 @2
             (blobRom $(loadRom 6 "ConvExample.weights"))
             (blobRom $(loadRom 2 "ConvExample.biases"))
        |> actS relu
        |> collect @2 @2
        |> maxPool @2 @4 @4 @4
        |> skid
{-# NOINLINE topEntity #-}
{-# ANN topEntity
  (Synthesize
    { t_name = "conv_example"
    , t_inputs = [PortName "clk", PortName "rst", PortName "en", PortName "in_data", PortName "out_ready"]
    , t_output = PortProduct "" [PortName "out_data", PortName "in_ready"]
    }) #-}
