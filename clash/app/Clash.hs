-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | The Clash compiler (same as the @clash@ binary from clash-ghc).
module Main (main) where

import Clash.Main (defaultMain)
import System.Environment (getArgs)

main :: IO ()
main = getArgs >>= defaultMain
