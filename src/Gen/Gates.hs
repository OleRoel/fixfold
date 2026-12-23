-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | The integer reference model of a gate network (docs/formats.md, section 6)
-- and its hash. The weights of the linear layer are B-bit values with f
-- fractional bits ('Gen.Quant.toFixed'); an output is
--
-- > saturate16 (bias + sum of the weights whose bit is set)
module Gen.Gates
  ( QGateNet (..)
  , quantizeGates
  , gateRef
  , gateHash
  , gateIn
  , gateFeatures
  , describeGates
  , gateFormula
  ) where

import Data.Bits (testBit)
import Data.Word (Word32)
import qualified Data.Vector.Unboxed as U

import Gen.Golden (Ref (..))
import Gen.Quant (Fmt (..), QLayer (..), fmtName, fmtWords, fnv16, quantize, satB)
import Onnx.Gates

data QGateNet = QGateNet
  { qgH, qgW :: !Int
  , qgThresholds :: [Int]
  , qgConvs  :: [GateConv]
  , qgLinear :: !QLayer
  }

quantizeGates :: Fmt -> GateNet -> QGateNet
quantizeGates fmt n = case quantize fmt [gnLinear n] of
  l : _ -> QGateNet (gnH n) (gnW n) (gnThresholds n) (gnConvs n) l
  [] -> error "quantizeGates: no layer"

gateIn :: QGateNet -> Int
gateIn n = qgH n * qgW n

-- | The bits the linear layer reads.
gateFeatures :: QGateNet -> Int
gateFeatures = qIn . qgLinear

gateRef :: Fmt -> QGateNet -> Ref
gateRef fmt n = Ref (gateHash fmt n) (gateIn n) (qOut (qgLinear n)) run
  where
    run px = linear (foldl' conv (U.concat [U.map (>= t) px | t <- qgThresholds n]) (qgConvs n))
    linear x =
      let l = qgLinear n
          row o = U.unsafeSlice (o * qIn l) (qIn l) (qW l)
       in U.generate (qOut l) $ \o -> satB 16 (qB l U.! o + U.sum (U.zipWith (\w b -> if b then w else 0) (row o) x))
    conv x c =
      let (h', w') = gateOutSize c
          (kk, q, lv) = (gcK c, gcPool c, 2 ^ gcDepth c)
          at ch y xx | y < 0 || y >= gcH c || xx < 0 || xx >= gcW c = False
                     | otherwise = U.unsafeIndex x ((ch * gcH c + y) * gcW c + xx)
          leaf y xx v = let (ch, r) = v `divMod` (kk * kk); (i, j) = r `divMod` kk
                         in at ch (y + i - kk `div` 2) (xx + j - kk `div` 2)
          kernel o y xx = tree (map (leaf y xx) (U.toList (U.slice (o * lv) lv (gcLeaves c)))) (U.toList (U.slice (o * (lv - 1)) (lv - 1) (gcGates c)))
       in U.generate (gcO c * h' * w') $ \ix ->
            let (o, r) = ix `divMod` (h' * w'); (y, xx) = r `divMod` w'
             in or [kernel o (y * q + i) (xx * q + j) | i <- [0 .. q - 1], j <- [0 .. q - 1]]
    tree [b] _ = b
    tree bs gs = let m = length bs `div` 2 in tree (level bs gs) (drop m gs)
    level (a : b : bs) (g : gs) = testBit g (2 * fromEnum a + fromEnum b) : level bs gs
    level _ _ = []

-- | FNV-1a as 'Gen.Quant.netHashOps': the format, 0x8601, H, W, the number of
-- thresholds and the thresholds; per convolution 0x8602, C, H, W, O, K,
-- depth, pooling, leaves, gates; 0x8603, inputs, outputs, weights, biases.
gateHash :: Fmt -> QGateNet -> Word32
gateHash fmt n = foldl' fnv16 2166136261 (fmtWords fmt ++ [0x8601, qgH n, qgW n, length (qgThresholds n)] ++ qgThresholds n ++ concatMap conv (qgConvs n) ++ lin (qgLinear n))
  where
    conv c = [0x8602, gcC c, gcH c, gcW c, gcO c, gcK c, gcDepth c, gcPool c] ++ U.toList (gcLeaves c) ++ U.toList (gcGates c)
    lin l = [0x8603, qIn l, qOut l] ++ U.toList (qW l) ++ U.toList (qB l)

describeGates :: Fmt -> QGateNet -> [String]
describeGates fmt n =
  (show (length (qgThresholds n)) ++ " bit planes of a " ++ show (qgH n) ++ "x" ++ show (qgW n) ++ " image, thresholds " ++ unwords (map show (qgThresholds n)))
    : [ "gates " ++ show (gcK c) ++ "x" ++ show (gcK c) ++ ", " ++ show (gcC c) ++ "x" ++ show (gcH c) ++ "x" ++ show (gcW c) ++ " -> " ++ show (gcO c)
          ++ " kernels of " ++ show (2 ^ gcDepth c - 1 :: Int) ++ " gates" ++ (if gcPool c > 1 then ", maxpool " ++ show (gcPool c) ++ "x" ++ show (gcPool c) else "")
      | c <- qgConvs n ]
    ++ ["linear " ++ show (qIn l) ++ " bits -> " ++ show (qOut l) ++ ", weights " ++ fmtName fmt]
  where l = qgLinear n

-- | A gate on two operands, in the operators of C (@&@, @|@, @^@, @~@);
-- the constants are given.
gateFormula :: String -> String -> Int -> String -> String -> String
gateFormula zero ones g a b = case g of
  0 -> zero
  1 -> "~(" ++ a ++ " | " ++ b ++ ")"
  2 -> "(~" ++ a ++ " & " ++ b ++ ")"
  3 -> "~" ++ a
  4 -> "(" ++ a ++ " & ~" ++ b ++ ")"
  5 -> "~" ++ b
  6 -> "(" ++ a ++ " ^ " ++ b ++ ")"
  7 -> "~(" ++ a ++ " & " ++ b ++ ")"
  8 -> "(" ++ a ++ " & " ++ b ++ ")"
  9 -> "~(" ++ a ++ " ^ " ++ b ++ ")"
  10 -> b
  11 -> "(~" ++ a ++ " | " ++ b ++ ")"
  12 -> a
  13 -> "(" ++ a ++ " | ~" ++ b ++ ")"
  14 -> "(" ++ a ++ " | " ++ b ++ ")"
  _ -> ones
