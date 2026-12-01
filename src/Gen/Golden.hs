-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | Golden files and the generator-level check: the quantized network
-- ('Gen.Quant.forward', no Clash) against a golden file's vectors.
--
-- Golden file format (docs/formats.md, section 3): header lines
-- @frac F@, @hash 0x...@, @inputs N@, @outputs M@ (and others, ignored), then
-- per vector a line @in x1 .. xN@ and a line @out y1 .. yM argmax k@ (raw
-- Q(16-F).F integers).
module Gen.Golden
  ( Golden (..)
  , parseGolden
  , Report (..)
  , checkGolden
  , renderGolden
  ) where

import qualified Data.Vector.Unboxed as U
import Numeric (readHex, showHex)
import Text.Read (readMaybe)

import Gen.Quant (QOp, forwardNet, netHashOps, qOpIn, qOpOut)

data Golden = Golden
  { gFrac    :: Int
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
  h <- field "hash" >>= \v -> case readHex (drop 2 v) of
    [(x, "")] -> Right x
    _ -> Left ("bad hash " ++ show v)
  vs <- vecs [l | l@(t : _) <- ls, t `elem` ["in", "out"]]
  Right (Golden f h vs)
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
-- file must use the network's fractional bits (the hash covers them).
checkGolden :: Int -> [QOp] -> Golden -> Report
checkGolden frac layers g =
  Report
    { rHashOk = gHash g == toInteger h && gFrac g == frac
    , rWant = "0x" ++ showHex h ""
    , rExact = length [() | (o, y) <- zip expected got, o == y]
    , rArgmax = length [() | (a, y) <- zip argmaxes got, argmax y == a]
    , rTotal = length (gVectors g)
    , rFirstBad = take 3 [(k, o, y) | (k, o, y) <- zip3 [1 ..] expected got, o /= y]
    }
  where
    h = netHashOps frac layers
    expected = [o | (_, o, _) <- gVectors g]
    argmaxes = [a | (_, _, a) <- gVectors g]
    got = [U.toList (forwardNet frac layers (U.fromList x)) | (x, _, _) <- gVectors g]

-- | First index of the maximum (as the hardware).
argmax :: [Int] -> Int
argmax ys = negate (snd (maximum (zip ys [0 :: Int, -1 ..])))

-- | A golden file for a network: the given input vectors (usually the
-- inputs of another golden file), outputs from 'forwardNet'. @lanes@ and @cycles@ are
-- left at 0: the nn_core top level fills them in ('Gen.Clash').
renderGolden :: Int -> [QOp] -> [[Int]] -> String
renderGolden frac ops xs =
  unlines $
    [ "# golden vectors of fixfold's reference model (raw Q" ++ show (16 - frac) ++ "." ++ show frac ++ " integers)"
    , "frac " ++ show frac
    , "hash 0x" ++ showHex (netHashOps frac ops) ""
    , "inputs " ++ show (case ops of o : _ -> qOpIn o; [] -> 0)
    , "outputs " ++ show (case reverse ops of o : _ -> qOpOut o; [] -> 0)
    , "lanes 0"
    , "cycles 0"
    , "vectors " ++ show (length xs)
    ]
      ++ concat
        [ ["in " ++ unwords (map show x), "out " ++ unwords (map show y) ++ " argmax " ++ show (argmax y)]
        | x <- xs
        , let y = U.toList (forwardNet frac ops (U.fromList x))
        ]
