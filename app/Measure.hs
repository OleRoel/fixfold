-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception

-- | Cycle counts of a generated CNN, by simulation (fixfold generate; the
-- generator does not compute a CNN's timing).
--
-- The generated files go into a small cabal project in the user's cache
-- directory (~/.cache/fixfold/measure-*), with two programs that print the
-- counts with fixfold-blocks' Blocks.Measure; @cabal run@ builds and runs
-- them. fixfold-blocks comes from a source directory ('BlocksDir': a checkout
-- of this repository, --blocks DIR) or from Hackage ('BlocksHackage'). The
-- project stays between runs, so only the generated modules are compiled
-- again; settings of the user's own (constraints, repositories) go in its
-- cabal.project.local, which fixfold does not touch.
module Measure
  ( Blocks (..)
  , defaultBlocks
  , describeBlocks
  , measureNet
  , measureCore
  ) where

import Control.Exception (IOException, try)
import Control.Monad (forM_, unless)
import Data.Bits (xor)
import Data.Char (ord)
import Data.List (intercalate)
import Data.Word (Word64)
import GHC.IO.Handle.Lock (LockMode (ExclusiveLock), hLock)
import Numeric (showHex)
import System.Directory
  ( XdgDirectory (XdgCache), createDirectoryIfMissing, doesFileExist, getXdgDirectory
  , makeAbsolute, removePathForcibly )
import System.Exit (ExitCode (..))
import System.FilePath ((</>))
import System.IO (IOMode (AppendMode), withFile)
import System.Process (CreateProcess (cwd), proc, readCreateProcessWithExitCode)
import Text.Read (readMaybe)

-- | Where the measuring programs take fixfold-blocks from.
data Blocks
  = BlocksDir FilePath -- ^ a source directory with fixfold-blocks.cabal
  | BlocksHackage      -- ^ the package index (Hackage)

-- | The versions of fixfold-blocks that have Blocks.Measure and the blocks
-- this fixfold generates code for.
blocksBounds :: String
blocksBounds = ">= 0.1.2 && < 0.2"

-- | Without --blocks: the checkout's clash/ if generate runs in a checkout of
-- this repository, else Hackage.
defaultBlocks :: IO Blocks
defaultBlocks = do
  here <- doesFileExist ("clash" </> "fixfold-blocks.cabal")
  if here then BlocksDir <$> makeAbsolute "clash" else pure BlocksHackage

describeBlocks :: Blocks -> String
describeBlocks (BlocksDir d) = "fixfold-blocks from " ++ d
describeBlocks BlocksHackage = "fixfold-blocks " ++ blocksBounds ++ " from Hackage"

-- | Latency and throughput of the generated network module @modName@ (with
-- its ROM files among @files@).
measureNet :: Blocks -> String -> [(FilePath, String)] -> IO (Either String (Int, Int))
measureNet blocks modName files = do
  r <- runMeasure blocks modName files False
  pure $ r >>= \out -> case [(l, t) | ["latency", ls, "throughput", ts] <- map words (lines out), Just l <- [readMaybe ls], Just t <- [readMaybe ts]] of
    [c] -> Right c
    _ -> Left ("unexpected output of the measurement:\n" ++ out)

-- | CYCLES of the generated NNCore over the bus (@files@ with NNCore.hs).
measureCore :: Blocks -> String -> [(FilePath, String)] -> IO (Either String Int)
measureCore blocks modName files = do
  r <- runMeasure blocks modName files True
  pure $ r >>= \out -> case [c | ["cycles", cs] <- map words (lines out), Just c <- [readMaybe cs]] of
    [c] -> Right c
    _ -> Left ("unexpected output of the measurement:\n" ++ out)

runMeasure :: Blocks -> String -> [(FilePath, String)] -> Bool -> IO (Either String String)
runMeasure blocks modName files core = do
  cache <- getXdgDirectory XdgCache "fixfold"
  let dir = cache </> projectName blocks
      gen = dir </> "gen"
      exe = if core then "measure-core" else "measure-net"
  createDirectoryIfMissing True dir
  -- one generate at a time per project (make -j, several terminals)
  withFile (dir </> "lock") AppendMode $ \h -> do
    hLock h ExclusiveLock
    removePathForcibly gen
    createDirectoryIfMissing True gen
    forM_ files $ \(name, text) -> writeFile (gen </> name) text
    createDirectoryIfMissing True (dir </> "main")
    writeIfChanged (dir </> "main" </> "MeasureNet.hs") (netMain modName)
    writeIfChanged (dir </> "main" </> "MeasureCore.hs") coreMain
    writeIfChanged (dir </> "fixfold-measure.cabal") (cabalFile modName ("NNCore.hs" `elem` map fst files))
    writeIfChanged (dir </> "cabal.project") (projectFile blocks)
    r <- try (readCreateProcessWithExitCode (proc "cabal" ["run", "-v0", "exe:" ++ exe]) {cwd = Just dir} "")
    pure $ case r of
      Left e -> Left ("could not run cabal (" ++ show (e :: IOException) ++ ")")
      Right (ExitSuccess, out, _) -> Right out
      Right (_, out, err) -> Left ("cabal run " ++ exe ++ " in " ++ dir ++ " failed:\n" ++ out ++ err)

-- | One project per source of fixfold-blocks, so that switching between a
-- checkout and Hackage does not rebuild everything.
projectName :: Blocks -> String
projectName BlocksHackage = "measure-hackage"
projectName (BlocksDir d) = "measure-" ++ showHex (fnv1a d) ""
  where
    fnv1a = foldl (\h c -> (h `xor` fromIntegral (ord c)) * 1099511628211) (14695981039346656037 :: Word64)

writeIfChanged :: FilePath -> String -> IO ()
writeIfChanged path text = do
  exists <- doesFileExist path
  old <- if exists then readFile' path else pure ""
  unless (exists && old == text) (writeFile path text)
  where
    readFile' p = readFile p >>= \s -> length s `seq` pure s

netMain :: String -> String
netMain modName = unlines
  [ "-- Written by fixfold generate: latency and throughput of " ++ modName ++ "."
  , "module Main (main) where"
  , ""
  , "import qualified Clash.Prelude as C"
  , "import Blocks.Measure (netCyclesReport)"
  , "import qualified " ++ modName ++ " as N"
  , ""
  , "main :: IO ()"
  , "main = putStrLn (netCyclesReport N.net (C.natToNum @N.InBeats) (C.natToNum @N.OutBeats))"
  ]

coreMain :: String
coreMain = unlines
  [ "-- Written by fixfold generate: CYCLES of NNCore over the bus."
  , "module Main (main) where"
  , ""
  , "import Blocks.Measure (coreCyclesReport)"
  , "import qualified NNCore"
  , ""
  , "main :: IO ()"
  , "main = putStrLn (coreCyclesReport NNCore.core)"
  ]

-- | The extensions and plugins of fixfold-blocks' library (common stanza
-- clash), which the generated modules are written for.
cabalFile :: String -> Bool -> String
cabalFile modName withCore = unlines $
  [ "cabal-version: 3.0"
  , "-- Written by fixfold generate to measure cycle counts; rewritten on every run."
  , "name:          fixfold-measure"
  , "version:       0"
  , "build-type:    Simple"
  , ""
  , "common measure"
  , "  default-language: Haskell2010"
  , "  default-extensions:"
  , "    BinaryLiterals ConstraintKinds DataKinds DeriveAnyClass DeriveGeneric"
  , "    DeriveLift FlexibleContexts KindSignatures NoStarIsType ScopedTypeVariables"
  , "    TemplateHaskell TupleSections TypeApplications TypeFamilies TypeOperators"
  , "  ghc-options:"
  , "    -O1 -w"
  , "    -fplugin GHC.TypeLits.Normalise"
  , "    -fplugin GHC.TypeLits.KnownNat.Solver"
  , "    -fplugin GHC.TypeLits.Extra.Solver"
  , "  hs-source-dirs: gen, main"
  , "  build-depends:"
  , "      base"
  , "    , clash-prelude"
  , "    , ghc-typelits-extra"
  , "    , ghc-typelits-knownnat"
  , "    , ghc-typelits-natnormalise"
  , "    , fixfold-blocks " ++ blocksBounds
  , ""
  , "executable measure-net"
  , "  import:        measure"
  , "  main-is:       MeasureNet.hs"
  , "  other-modules: " ++ modName
  ]
  ++ (if withCore
        then [ ""
             , "executable measure-core"
             , "  import:        measure"
             , "  main-is:       MeasureCore.hs"
             , "  other-modules: " ++ intercalate ", " [modName, "NNCore"]
             ]
        else [])

projectFile :: Blocks -> String
projectFile blocks = unlines $
  [ "-- Written by fixfold generate; rewritten on every run. Settings of your own"
  , "-- (constraints, repositories) go in cabal.project.local."
  , "packages: ."
  ]
  ++ (case blocks of BlocksDir d -> ["          " ++ d]; BlocksHackage -> [])
  ++ ["", "write-ghc-environment-files: never"]
