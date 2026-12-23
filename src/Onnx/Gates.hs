-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | Logic gate networks (docs/formats.md, section 6): an 8-bit image becomes
-- bit planes, convolutions made of two-input gates follow, and one linear
-- layer adds up the weights of the bits that are set.
--
-- >  GreaterOrEqual (pixels, thresholds [P, 1, 1]), Cast    P bit planes
-- >  fixfold.gates.LogicConv (x, leaves, gates)             trees of gates
-- >  MaxPool (after a LogicConv)                            OR
-- >  Flatten / Reshape, Gemm                                the linear layer
--
-- LogicConv is an ONNX function: a model carries its body in standard
-- operators, so other runtimes compute it too (scripts/gates_onnx.py). Only
-- the node is read here, not the body.
module Onnx.Gates
  ( GateNet (..)
  , GateConv (..)
  , gateOutSize
  , hasGates
  , toGateNet
  ) where

import Control.Monad (foldM, unless)
import Data.List (intercalate)
import qualified Data.Map.Strict as M
import qualified Data.Vector.Unboxed as U

import Onnx.Chain (Act (..), Layer (..), outOf, walk)
import Onnx.Model

data GateNet = GateNet
  { gnH, gnW :: !Int
  , gnThresholds :: [Int]   -- ^ plane p is (pixel >= threshold p), 0..255
  , gnConvs  :: [GateConv]  -- ^ at least one
  , gnLinear :: !Layer      -- ^ on the bits, channel-major as ONNX's Flatten
  }

-- | A convolution whose kernels are binary trees of two-input gates, K x K
-- (odd) with zero padding K div 2, stride 1, then Q x Q max pooling (Q = 1:
-- none), floor.
data GateConv = GateConv
  { gcC, gcH, gcW :: !Int
  , gcO     :: !Int
  , gcK     :: !Int
  , gcDepth :: !Int
  , gcPool  :: !Int
  , gcLeaves :: !(U.Vector Int) -- ^ O x 2^depth: channel * K * K + row * K + column
  , gcGates  :: !(U.Vector Int) -- ^ O x (2^depth - 1), the leaves' level first; gate g gives bit 2a + b of g
  }

-- | Rows and columns after the pooling.
gateOutSize :: GateConv -> (Int, Int)
gateOutSize c = (gcH c `div` gcPool c, gcW c `div` gcPool c)

gateDomain :: String
gateDomain = "fixfold.gates"

hasGates :: Graph -> Bool
hasGates g = any ((== gateDomain) . nDomain) (gNodes g)

-- | What has been read so far.
data St
  = Pixels
  | Compared [Int]
  | Planes [Int] [GateConv] Bool -- ^ thresholds, convolutions (last first), pooling allowed next
  | Flat [Int] [GateConv]
  | Done [Int] [GateConv] Layer

toGateNet :: Graph -> Either String GateNet
toGateNet g = do
  (inName, h, w) <- case gInputs g of
    [(i, Just [_, Just 1, Just h, Just w])] -> Right (i, h, w)
    _ -> Left "a gate network needs one input [batch, 1, H, W] (8-bit pixels)"
  outName <- case gOutputs g of
    [(o, _)] -> Right o
    os -> Left ("expected one graph output, found " ++ show (length os))
  chain <- walk (gNodes g) outName inName
  unless (length chain == length (gNodes g)) $
    Left ("nodes off the input -> output chain: " ++ intercalate ", " [describe n | n <- gNodes g, outOf n `notElem` map outOf chain])
  st <- foldM (step h w) Pixels (zip (inName : map outOf chain) chain)
  case st of
    Done th cs l -> Right (GateNet h w th (reverse cs) l)
    _ -> Left "a gate network must end in one linear layer (Gemm)"
  where
    step h w st (cur, n) = do
      unless (take 1 (nIns n) == [cur]) $ Left (describe n ++ ": the data must be the first input")
      case (nDomain n, nOp n, st) of
        ("", "GreaterOrEqual", Pixels) -> do
          t <- constIn n 1
          let ts = map ceiling (U.toList (tVals t)) :: [Int]
          unless (tDims t `elem` [[length ts, 1, 1], [1, length ts, 1, 1]] || length ts == 1) $
            Left (describe n ++ ": thresholds of shape " ++ show (tDims t) ++ ", expected [P, 1, 1]")
          unless (not (null ts) && all (\v -> v >= 0 && v <= 255) ts) $ Left (describe n ++ ": thresholds must be in 0..255")
          Right (Compared ts)
        ("", "Cast", Compared ts) -> Right (Planes ts [] False)
        (d, "LogicConv", Planes ts cs _) | d == gateDomain -> do
          let (c, hh, ww) = shape h w ts cs
          leaves <- constIn n 1
          gates <- constIn n 2
          k <- case lookup "kernel_shape" (nAttrs n) of
            Just (AInts [k, k']) | k == k', odd k -> Right k
            _ -> Left (describe n ++ ": kernel_shape must be [k, k] with k odd")
          depth <- case lookup "depth" (nAttrs n) of
            Just (AInt d') | d' >= 1, d' <= 6 -> Right d'
            _ -> Left (describe n ++ ": depth must be 1..6")
          o <- case (tDims leaves, tDims gates) of
            ([o, l], [o', t]) | o == o', o >= 1, l == 2 ^ depth, t == l - 1 -> Right o
            ds -> Left (describe n ++ ": leaves and gates of shape " ++ show ds ++ " do not fit depth " ++ show depth)
          let ints = U.map round . tVals
              (lv, gv) = (ints leaves, ints gates)
          unless (U.all (\v -> v >= 0 && v < c * k * k) lv) $
            Left (describe n ++ ": a leaf outside the " ++ show c ++ " x " ++ show k ++ " x " ++ show k ++ " patch")
          unless (U.all (\v -> v >= 0 && v < 16) gv) $ Left (describe n ++ ": gates must be 0..15")
          Right (Planes ts (GateConv c hh ww o k depth 1 lv gv : cs) True)
        ("", "MaxPool", Planes ts (c : cs) True) -> do
          q <- case lookup "kernel_shape" (nAttrs n) of
            Just (AInts [q, q']) | q == q', q >= 1, q <= min (gcH c) (gcW c) -> Right q
            _ -> Left (describe n ++ ": only a square kernel_shape is supported")
          unless (ints' n "strides" [1, 1] == [q, q] && ints' n "pads" [0, 0, 0, 0] == [0, 0, 0, 0]
                    && ints' n "dilations" [1, 1] == [1, 1] && intAttr n "ceil_mode" 0 == 0
                    && maybe True isValid (lookup "auto_pad" (nAttrs n))) $
            Left (describe n ++ ": only stride = kernel, no padding, no ceil_mode")
          Right (Planes ts (c {gcPool = q} : cs) False)
        ("", "Flatten", Planes ts cs@(_ : _) _) | intAttr n "axis" 1 == 1 -> Right (Flat ts cs)
        ("", "Gemm", Flat ts cs) -> do
          wt <- constIn n 1
          let (c, hh, ww) = shape h w ts cs
              nIn = c * hh * ww
          unless (intAttr n "transB" 0 == 1 && intAttr n "transA" 0 == 0 && fAttr n "alpha" == 1 && fAttr n "beta" == 1) $
            Left (describe n ++ ": only transB = 1, transA = 0, alpha = beta = 1")
          o <- case tDims wt of
            [o, i] | i == nIn -> Right o
            ds -> Left (describe n ++ ": weights of shape " ++ show ds ++ ", expected [O, " ++ show nIn ++ "]")
          b <- case drop 2 (nIns n) of
            x : _ | not (null x) -> tVals <$> constIn n 2
            _ -> Right (U.replicate o 0)
          unless (U.length b == o) $ Left (describe n ++ ": " ++ show (U.length b) ++ " biases for " ++ show o ++ " outputs")
          Right (Done ts cs (Layer nIn o Linear (tVals wt) b))
        ("", "Identity", _) -> Right st
        _ -> Left (describe n ++ ": not supported here in a gate network (GreaterOrEqual, Cast, then LogicConv with an optional MaxPool each, Flatten, Gemm)")
    -- the image after the convolutions so far (last first)
    shape h w ts cs = case cs of
      [] -> (length ts, h, w)
      c : _ -> let (hh, ww) = gateOutSize c in (gcO c, hh, ww)
    consts = gInits g
    constIn n i = case drop i (nIns n) of
      x : _ | Just t <- M.lookup x consts -> Right t
      _ -> Left (describe n ++ ": input " ++ show i ++ " must be a constant")
    ints' n k def = case lookup k (nAttrs n) of Just (AInts v) -> v; _ -> def
    intAttr n k def = case lookup k (nAttrs n) of Just (AInt v) -> v; _ -> def :: Int
    fAttr n k = case lookup k (nAttrs n) of Just (AFloat v) -> v; _ -> 1
    isValid a = case a of AStr s -> s `elem` ["NOTSET", "VALID"]; _ -> False
