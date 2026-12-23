-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | Golden files and the generator-level check: the quantized network
-- ('Gen.Quant.forward', no Clash) against a golden file's vectors.
--
-- Golden file format (docs/formats.md, section 3): header lines
-- @frac F@, @hash 0x...@, @inputs N@, @outputs M@, optional @bits B@ (default
-- 16; others ignored), then per vector a line @in x1 .. xN@ and a line
-- @out y1 .. yM argmax k@ (raw Q(B-F).F integers; the outputs 16 bit).
module Gen.Golden
  ( Golden (..)
  , parseGolden
  , Report (..)
  , checkGolden
  , renderGolden
  , Ref (..)
  , netRef
  , checkGoldenRef
  , renderGoldenRef
  ) where

import qualified Data.Vector.Unboxed as U
import Data.Word (Word32)
import Numeric (readHex, showHex)
import Text.Read (readMaybe)

import Gen.Quant (Fmt (..), QOp, fmtName, forwardNet, netHashOps, qOpIn, qOpOut)

data Golden = Golden
  { gFrac    :: Int
  , gBits    :: Int
  , gHash    :: Integer
  , gVectors :: [([Int], [Int], Int)] -- ^ (inputs, outputs, argmax)
  }

parseGolden :: String -> Either String Golden
parseGolden txt = do
  let ls = [words l | l <- lines txt, take 1 l /= "#", not (null (words l))]
      field k = case [v | [k', v] <- ls, k' == k] of
        v : _ -> Right v
        [] -> Left ("no '" ++ k ++ "' line")
  f <- field "frac" >>= num
  b <- either (const (Right 16)) num (field "bits")
  h <- field "hash" >>= \v -> case readHex (drop 2 v) of
    [(x, "")] -> Right x
    _ -> Left ("bad hash " ++ show v)
  vs <- vecs [l | l@(t : _) <- ls, t `elem` ["in", "out"]]
  Right (Golden f b h vs)
  where
    num v = maybe (Left ("not a number: " ++ show v)) Right (readMaybe v)
    vecs (("in" : xs) : ("out" : ys) : rest) = do
      xs' <- mapM num xs
      (outs, am) <- case break (== "argmax") ys of
        (os, ["argmax", a]) -> (,) <$> mapM num os <*> num a
        _ -> Left "an 'out' line without 'argmax k' at its end"
      ((xs', outs, am) :) <$> vecs rest
    vecs [] = Right []
    vecs _ = Left "'in' and 'out' lines do not alternate"

data Report = Report
  { rHashOk  :: Bool
  , rWant    :: String           -- ^ the network's hash, 0x...
  , rExact   :: Int              -- ^ vectors with every output equal
  , rArgmax  :: Int              -- ^ vectors with the same argmax
  , rTotal   :: Int
  , rFirstBad :: [(Int, [Int], [Int])] -- ^ (vector, expected, got), at most 3
  }

-- | Run the quantized network on every golden input and compare. The golden
-- file must use the network's format (the hash covers it).
checkGolden :: Fmt -> [QOp] -> Golden -> Report
checkGolden fmt = checkGoldenRef fmt . netRef fmt

-- | What a golden file needs of a network: its hash, numbers of inputs and
-- outputs, and the reference model.
data Ref = Ref
  { refHash :: Word32
  , refIn   :: Int
  , refOut  :: Int
  , refRun  :: U.Vector Int -> U.Vector Int
  }

netRef :: Fmt -> [QOp] -> Ref
netRef fmt ops =
  Ref (netHashOps fmt ops) (case ops of o : _ -> qOpIn o; [] -> 0) (case reverse ops of o : _ -> qOpOut o; [] -> 0) (forwardNet fmt ops)

checkGoldenRef :: Fmt -> Ref -> Golden -> Report
checkGoldenRef fmt ref g =
  Report
    { rHashOk = gHash g == toInteger h && gFrac g == fmtFrac fmt && gBits g == fmtBits fmt
    , rWant = "0x" ++ showHex h ""
    , rExact = length [() | (o, y) <- zip expected got, o == y]
    , rArgmax = length [() | (a, y) <- zip argmaxes got, argmax y == a]
    , rTotal = length (gVectors g)
    , rFirstBad = take 3 [(k, o, y) | (k, o, y) <- zip3 [1 ..] expected got, o /= y]
    }
  where
    h = refHash ref
    expected = [o | (_, o, _) <- gVectors g]
    argmaxes = [a | (_, _, a) <- gVectors g]
    got = [U.toList (refRun ref (U.fromList x)) | (x, _, _) <- gVectors g]

-- | First index of the maximum (as the hardware).
argmax :: [Int] -> Int
argmax ys = negate (snd (maximum (zip ys [0 :: Int, -1 ..])))

-- | A golden file for a network: the given input vectors (usually the
-- inputs of another golden file), outputs from 'forwardNet'. @lanes@ and @cycles@ are
-- left at 0: the nn_core top level fills them in ('Gen.Clash'). A @bits@ line
-- only for B /= 16, so 16-bit files stay as they were.
renderGolden :: Fmt -> [QOp] -> [[Int]] -> String
renderGolden fmt = renderGoldenRef fmt . netRef fmt

renderGoldenRef :: Fmt -> Ref -> [[Int]] -> String
renderGoldenRef fmt ref xs =
  unlines $
    [ "# golden vectors of fixfold's reference model (raw " ++ fmtName fmt ++ " integers"
        ++ (if fmtBits fmt /= 16 then ", outputs 16 bit)" else ")")
    , "frac " ++ show (fmtFrac fmt)
    ]
      ++ ["bits " ++ show (fmtBits fmt) | fmtBits fmt /= 16]
      ++
    [ "hash 0x" ++ showHex (refHash ref) ""
    , "inputs " ++ show (refIn ref)
    , "outputs " ++ show (refOut ref)
    , "lanes 0"
    , "cycles 0"
    , "vectors " ++ show (length xs)
    ]
      ++ concat
        [ ["in " ++ unwords (map show x), "out " ++ unwords (map show y) ++ " argmax " ++ show (argmax y)]
        | x <- xs
        , let y = U.toList (refRun ref (U.fromList x))
        ]
