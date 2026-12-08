-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE NoImplicitPrelude #-}

-- | Read-only memories for weights and biases (docs/design.md, "Decisions").
--
-- Blocks take a ROM as a function ('Rom'), so the same block runs on a
-- synthesisable 'MemBlob' ROM in a generated top level ('blobRom' with
-- 'loadRom') and on a plain Haskell list in the tests ('listRom').
--
-- ROM file format (docs/formats.md, section 4): one ROM word per line,
-- @p@ decimal integers, element 0 first. In the 'MemBlob' word element 0 is
-- the most significant, which is the order 'unpack' gives a 'Vec'. Values are
-- 16 bit ('loadRom') or b bit ('loadRomB').
module Blocks.Rom
  ( Rom
  , blobRom
  , vecRom
  , listRom
  , loadRom
  , loadRomB
  ) where

import Clash.Prelude hiding (someNatVal)
import qualified Data.Array as A
import Data.Proxy (Proxy (..))
import GHC.TypeNats (someNatVal)
import Language.Haskell.TH (ExpQ, Loc (..), Q, location, runIO)
import Language.Haskell.TH.Syntax (addDependentFile)
import qualified Prelude as P
import System.FilePath (takeDirectory, (</>))

-- | A ROM of @d@ words: read address in cycle t, its word in cycle t+1
-- (read latency 1, like 'blockRam').
type Rom dom d a = Signal dom (Index d) -> Signal dom a

-- | A ROM of p values per word from a 'MemBlob' (block RAM on the FPGA). The
-- blob must reach 'romBlob' as a literal, so pass the 'loadRom' splice
-- directly as the argument.
--
-- The blob may have more words (n) than the ROM is read at (d): Clash 1.10.2
-- writes a one-word 'romBlob' as a one-element VHDL aggregate @( x"..." )@,
-- which is a parenthesised expression, not an array, and Quartus rejects it.
-- So the generator pads one-line ROM files to two lines.
blobRom
  :: (HiddenClock dom, HiddenEnable dom, KnownNat n, KnownNat d, KnownNat p, KnownNat b, d <= n)
  => MemBlob n (p * b) -> Rom dom d (Vec p (Signed b))
blobRom blob = fmap unpack . romBlob blob

-- | A ROM whose words are constants in the logic (LUTs, no block RAM): the
-- address is registered, the word looked up from the table. With one word
-- (d = 1) the address has no bits and the ROM is the constant word itself, so
-- a block multiplying by it multiplies by constants, which synthesis reduces
-- (by 0 and +-2^j: to wiring, a negation, nothing). For small tables of
-- constant weights, e.g. the fixed basis of a depthwise convolution.
vecRom :: (HiddenClock dom, HiddenEnable dom, KnownNat d, 1 <= d) => Vec d a -> Rom dom d a
vecRom tbl = fmap (tbl !!) . delay 0

-- | Simulation-only ROM from a list of words (address 0 first).
listRom :: forall dom d a. (HiddenClock dom, HiddenEnable dom, KnownNat d, NFDataX a) => [a] -> Rom dom d a
listRom ws = delay (deepErrorX "listRom: no read yet") . fmap (arr A.!)
  where
    arr = A.listArray (0, maxBound) (P.take (natToNum @d) (ws P.++ P.repeat (deepErrorX "listRom: short list")))

-- | Splice: a 'MemBlob' of 16-bit values, p per word, from a ROM file
-- (path relative to the directory of the module that uses the splice).
-- The blob's depth is the number of lines.
loadRom :: P.Int -> FilePath -> ExpQ
loadRom = loadRomB 16

-- | As 'loadRom', with values of b bits (2 .. 16); a value outside the range fails.
loadRomB :: P.Int -> P.Int -> FilePath -> ExpQ
loadRomB b p rel = do
  loc <- location
  let path = takeDirectory (loc_filename loc) </> rel
  addDependentFile path
  rows <- runIO (P.map (P.map P.read . P.words) . P.lines <$> P.readFile path) :: Q [[P.Integer]]
  case [r | r <- rows, P.length r P./= p] of
    [] -> P.pure ()
    r : _ -> P.fail (path P.++ ": a row has " P.++ P.show (P.length r) P.++ " values, expected " P.++ P.show p)
  let range = 2 P.^ b :: P.Integer
  case [v | r <- rows, v <- r, v P.< P.negate (range `P.div` 2) P.|| v P.>= range `P.div` 2] of
    [] -> P.pure ()
    v : _ -> P.fail (path P.++ ": the value " P.++ P.show v P.++ " does not fit " P.++ P.show b P.++ " bits")
  let word = P.foldl (\acc v -> acc P.* range P.+ (v `P.mod` range)) 0
  case someNatVal (P.fromIntegral (b P.* p)) of
    SomeNat (_ :: Proxy w) -> memBlobTH Nothing (P.map (P.fromInteger . word) rows :: [BitVector w])
