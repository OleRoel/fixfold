-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE NoImplicitPrelude #-}
-- createDomain generates orphan instances and an unused helper.
{-# OPTIONS_GHC -Wno-orphans -Wno-unused-top-binds #-}

-- | The clock domain of the generated designs: 100 MHz, synchronous reset.
-- The resource and timing numbers in docs/design.md are for this clock.
module Blocks.Domain (Dom100) where

import Clash.Prelude

createDomain vSystem {vName = "Dom100", vPeriod = 10000, vResetKind = Synchronous}
