-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise -fplugin GHC.TypeLits.KnownNat.Solver #-}

-- | CYCLES of a generated NNCore (fixfold generate --top nncore), by
-- simulation over the bus: one START on the (zero) input buffer, then CYCLES
-- read every cycle until it is set. fixfold generate runs this (`make
-- measure-avalon GEN_DIR=...`) for CNNs: their backpressure makes the
-- wrapper's input queue lose cycles, so CYCLES is more than the network's
-- stream latency + Blocks.Avalon.avalonOverhead. Prints
--
-- > cycles C
--
-- Not built by cabal (NNCore.hs and Net.hs are generated).
module Main (main) where

import Clash.Prelude (BitVector, simulate, unbundle)
import qualified Clash.Prelude as C

import Blocks.Domain (Dom100)
import qualified NNCore

type BusIn = (BitVector 12, C.Bit, C.Bit, BitVector 32)

main :: IO ()
main = do
  let nop = (0, 0, 0, 0) :: BusIn
      start = (0x1, 0, 1, 1) :: BusIn
      rdCycles = (0x7, 1, 0, 0) :: BusIn
      ins = replicate 4 nop ++ [start] ++ repeat rdCycles
      outs = simulate @Dom100 (\s -> let (a, r, w, d) = unbundle s in NNCore.core a r w d) ins
      -- readdata belongs to the read one cycle earlier; CYCLES is 0 until the first run ends
      vals = drop 6 outs
  case filter (/= 0) (take 10000000 vals) of
    v : _ -> putStrLn ("cycles " ++ show (toInteger v))
    [] -> putStrLn "no result"
