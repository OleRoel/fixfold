-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE NoImplicitPrelude #-}

-- | Synthesis check of the stream blocks: skid |> ReLU |> skid on beats of
-- four Q8.8 values. Not a real design; `make example-vhdl` compiles it.
module PassThrough (topEntity) where

import Clash.Prelude

import Blocks.Act (actS, relu)
import Blocks.Domain (Dom100)
import Blocks.Fixed (Value)
import Blocks.Stream (skid, (|>))

topEntity
  :: Clock Dom100 -> Reset Dom100 -> Enable Dom100
  -> Signal Dom100 (Maybe (Vec 4 Value)) -- ^ input stream
  -> Signal Dom100 Bool                  -- ^ ready from downstream
  -> (Signal Dom100 (Maybe (Vec 4 Value)), Signal Dom100 Bool)
topEntity = exposeClockResetEnable (curry (skid |> actS relu |> skid))
{-# NOINLINE topEntity #-}
{-# ANN topEntity
  (Synthesize
    { t_name = "pass_through"
    , t_inputs = [PortName "clk", PortName "rst", PortName "en", PortName "in_data", PortName "out_ready"]
    , t_output = PortProduct "" [PortName "out_data", PortName "in_ready"]
    }) #-}
