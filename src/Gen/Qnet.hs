-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | network.qnet (@generate --qnet@): the quantized network as text, for
-- SiliconBrain, a project that uses fixfold. Its host tool (nncore:
-- bit-exact check, camera soft scaling) and its PC mock core read it
-- (SiliconBrain sw/include/qnet.h) and compute the same integers as the
-- generated core. A compatibility output, not one of fixfold's own
-- formats (docs/formats.md); for software, the C target (Gen.C) is the
-- general way:
--
-- > qnet 2 / frac F / hash 0x.. / lanes N / layers L      header
-- > layer IN OUT ACT, OUT rows of IN weights, OUT biases  dense
-- > conv C H W O K ACT, O*C*K*K weights (ONNX order), O biases
-- > conv C H W O K ACT P, ...                             version 4: zero padding P
-- > conv C H W O K ACT P G, O*(C/G)*K*K weights, ...       version 5: groups G
-- >                                                      version 6: as 5, B bits (header line "bits B")
-- > pool C H W K
-- > table ACT N, then N values                            Sigmoid / Tanh table (version 3)
--
-- Version 1 (nn-train's) has dense layers only; a dense chain is written as
-- version 1, a CNN as version 2. Activations: none, relu, leaky<k>, sigmoid,
-- tanh. A network with sigmoid or tanh is version 3: after the header, one
-- table per such activation ('Gen.Quant.actTable', indexed by
-- 'Gen.Quant.actIndex'), so SiliconBrain computes them with the same integers.
-- A network with a padded convolution is version 4 (tables as in version 3):
-- every conv line has a seventh field, the padding P (output O x (H+2P-K+1)
-- x (W+2P-K+1), zeros outside the image). A network with a grouped
-- convolution (ONNX group > 1, e.g. depthwise) is version 5: every conv line
-- has P and an eighth field, the groups G (output o sees input channels
-- (o div (O/G)) * (C/G) .. + C/G - 1; weights O x C/G x K x K). A network of B < 16 bits (--bits) is version 6: conv lines as
-- in version 5 and a header line @bits B@: every layer but the last saturates
-- to B bits (the last one to 16), as do the inputs. Inputs are in
-- ONNX's order (an image channel-major) in every version.
module Gen.Qnet (renderQnet) where

import Numeric (showHex)
import qualified Data.Vector.Unboxed as U

import Gen.Quant (Fmt (..), QConv (..), QLayer (..), QOp (..), actTable, netHashOps)
import Onnx.Chain (Act (..))

renderQnet :: Fmt -> Int -> [QOp] -> String
renderQnet fmt@(Fmt bits frac) lanes ops =
  unlines $
    [ "qnet " ++ (if bits < 16 then "6" else if grouped then "5" else if padded then "4" else if not (null tableActs) then "3" else if cnn then "2" else "1")
    , "# written by fixfold (Gen.Qnet), Q" ++ show (bits - frac) ++ "." ++ show frac
    , "frac " ++ show frac
    , "hash 0x" ++ showHex (netHashOps fmt ops) ""
    , "lanes " ++ show lanes
    , "layers " ++ show (length [() | op <- ops, isMac op])
    ]
      ++ ["bits " ++ show bits | bits < 16]
      ++ concat [[unwords ["table", act a, show (U.length tb)], row tb] | a <- tableActs, Just tb <- [actTable fmt a]]
      ++ concatMap opLines ops
  where
    acts = concatMap opActs ops
    opActs (QDense l) = [qAct l]
    opActs (QConvOp c) = [qcAct c]
    opActs _ = []
    tableActs = [a | a <- [Sigmoid, Tanh], a `elem` acts]
    cnn = any (not . isDense) ops
    padded = or [qcP c > 0 | QConvOp c <- ops]
    grouped = bits < 16 || or [qcG c > 1 | QConvOp c <- ops]
    isDense (QDense _) = True
    isDense _ = False
    isMac (QPool {}) = False
    isMac _ = True
    act Linear = "none"
    act ReLU = "relu"
    act (LeakyReLU k) = "leaky" ++ show k
    act Sigmoid = "sigmoid"
    act Tanh = "tanh"
    row = unwords . map show . U.toList
    chunks n v
      | U.null v = []
      | otherwise = U.take n v : chunks n (U.drop n v)
    opLines (QDense l) =
      unwords ["layer", show (qIn l), show (qOut l), act (qAct l)] : map row (chunks (qIn l) (qW l)) ++ [row (qB l)]
    opLines (QConvOp (QConv c h w o k p g a wt b)) =
      unwords (["conv", show c, show h, show w, show o, show k, act a] ++ [show p | padded || grouped] ++ [show g | grouped])
        : map row (chunks ((c `div` g) * k * k) wt) ++ [row b]
    opLines (QPool c h w k) = [unwords ["pool", show c, show h, show w, show k]]
