-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | The graph as a chain of operators ('toNet'): dense layers (MLPs), 2-D
-- convolutions and max pooling (small CNNs), for the reference model, the
-- golden files and both targets.
--
-- Supported:
--
-- >  Gemm (transA = 0), MatMul [+ Add]   dense layer (weights/bias constant)
-- >  Relu                                ReLU of the dense layer before
-- >  LeakyRelu, alpha = 2^-k (k 1..15)   LeakyReLU (negative x >> k)
-- >  Sigmoid, Tanh                       table activation of the layer before
--                                       ('Gen.Quant.actTable')
-- >  Flatten (axis 1), Reshape [n, k]    nothing (rewiring)
-- >  Identity, Dropout                   nothing
-- >  Softmax / LogSoftmax at the end     dropped (argmax unchanged), noted
--
-- CNNs ('toNet'; values are images C x H x W, stored channel-major as ONNX):
--
-- >  Reshape [n, C, H, W]                features -> image (n = batch: -1, 0, 1)
-- >  Conv                                2-D, square kernel, stride 1, zero padding
-- >                                      p < k on all four sides (pads [p,p,p,p] or
-- >                                      auto_pad SAME_* with odd k), no dilation,
-- >                                      constant weights; group G dividing C and O
-- >                                      (G = C: depthwise)
-- >  Relu / LeakyRelu after Conv         its activation
-- >  MaxPool                             square kernel = stride, no padding, floor
-- >  Flatten (axis 1), Reshape [n, k]    image -> features (channel-major)
--
-- When the generator handles general graphs (Conv, Add of two streams), this
-- becomes one case of a graph walk instead of the whole of it.
module Onnx.Chain
  ( Act (..)
  , Layer (..)
  , Conv (..)
  , Op (..)
  , opOuts
  , toNet
  , walk
  , outOf
  , actName
  ) where

import Control.Monad (foldM, unless, when)
import Data.List (intercalate)
import qualified Data.Map.Strict as M
import qualified Data.Vector.Unboxed as U

import Onnx.Model

data Act
  = Linear
  | ReLU
  | LeakyReLU !Int -- ^ slope 2^-k for negative inputs, k = 1..15
  | Sigmoid        -- ^ by lookup table ('Gen.Quant.actTable')
  | Tanh           -- ^ by lookup table ('Gen.Quant.actTable')
  deriving (Eq, Show)

actName :: Act -> String
actName Linear = "linear"
actName ReLU = "relu"
actName (LeakyReLU k) = "leaky" ++ show k
actName Sigmoid = "sigmoid"
actName Tanh = "tanh"

-- | A dense layer y = act (W x + b), real-valued as in the file.
data Layer = Layer
  { lIn  :: !Int
  , lOut :: !Int
  , lAct :: !Act
  , lW   :: !(U.Vector Double) -- ^ lOut * lIn, output-major (row o = neuron o)
  , lB   :: !(U.Vector Double) -- ^ lOut
  }
  deriving (Show)

-- | A 2-D convolution y = act (W * x + b) on a C x H x W image, square
-- kernel K, stride 1, P rows / columns of zeros on every side: output
-- O x (H+2P-K+1) x (W+2P-K+1).
data Conv = Conv
  { cC, cH, cW :: !Int -- ^ input image
  , cO   :: !Int       -- ^ output channels
  , cK   :: !Int       -- ^ kernel size
  , cP   :: !Int       -- ^ zero padding on every side (0 .. K-1)
  , cG   :: !Int       -- ^ groups (ONNX group): output o sees input channels
                       -- (o div (O/G)) * (C/G) .. + C/G - 1; 1 = an ordinary convolution
  , cAct :: !Act
  , cWt  :: !(U.Vector Double) -- ^ O x (C/G) x K x K (ONNX order)
  , cB   :: !(U.Vector Double) -- ^ O
  }
  deriving (Show)

-- | One operator of the chain. Values between them are flat vectors; an
-- image is stored channel-major (c, y, x), as ONNX's Flatten reads it.
data Op
  = ODense !Layer
  | OConv !Conv
  | OPool !Int !Int !Int !Int -- ^ C H W of the input, kernel = stride K
  deriving (Show)

-- | Number of values an operator produces.
opOuts :: Op -> Int
opOuts (ODense l) = lOut l
opOuts (OConv c) = cO c * (cH c + 2 * cP c - cK c + 1) * (cW c + 2 * cP c - cK c + 1)
opOuts (OPool c h w k) = c * (h `div` k) * (w `div` k)

-- | The operators from the graph input to the graph output, plus notes on
-- what was dropped.
toNet :: Graph -> Either String ([Op], [String])
toNet g = do
  let consts = gInits g
      compute = gNodes g
  (inName, inShape) <- case gInputs g of
    [i] -> Right i
    is -> Left ("expected one graph input, found " ++ show (length is))
  outName <- case gOutputs g of
    [(o, _)] -> Right o
    os -> Left ("expected one graph output, found " ++ show (length os))
  chain <- walk compute outName inName
  unless (length chain == length compute) $
    Left ("nodes off the input -> output chain: " ++ intercalate ", " [describe n | n <- compute, nName n `notElem` map nName chain])
  let rank = maybe 2 length inShape
      feat = case inShape of
        Just [Just n] -> Just n
        Just (_ : ds) | all (/= Nothing) ds, not (null ds) -> Just (product [d | Just d <- ds])
        _ -> Nothing
      img = case inShape of
        Just [_, Just c, Just h, Just w] -> Just (c, h, w)
        _ -> Nothing
      lastIx = length chain - 1
  St _ _ _ layers _ notes <-
    foldM (step consts) (St rank feat img [] False []) (zip3 [0 ..] (inName : map outOf chain) (map (\n -> (n, lastIx)) chain))
  unless (any isDense layers) $ Left "the graph has no dense layer"
  Right (reverse layers, reverse notes)
  where
    isDense (ODense _) = True
    isDense _ = False

-- | First output (the walk ensures chain nodes have one).
outOf :: Node -> String
outOf n = case nOuts n of
  o : _ -> o
  [] -> ""

-- | The nodes from the input value to the output value, in order.
walk :: [Node] -> String -> String -> Either String [Node]
walk compute outName = go
  where
    go cur
      | cur == outName = Right []
      | otherwise = case [n | n <- compute, cur `elem` nIns n] of
          [n] -> case nOuts n of
            o : _ | not (null o) -> (n :) <$> go o
            _ -> Left (describe n ++ ": no output")
          [] -> Left ("value '" ++ cur ++ "' does not reach the graph output '" ++ outName ++ "'")
          ns -> Left ("value '" ++ cur ++ "' feeds " ++ show (length ns) ++ " nodes; only chains are supported")

-- | Translation state: rank of the current value (2 = [batch, features]),
-- its feature count if known, its image shape (C, H, W) if it is a known
-- rank-4 image, finished operators (last first), whether the last node was a
-- dense layer or convolution (an Add may still go into a dense bias, an
-- activation into either), notes.
data St = St !Int !(Maybe Int) !(Maybe (Int, Int, Int)) [Op] !Bool [String]

step :: M.Map String Tensor -> St -> (Int, String, (Node, Int)) -> Either String St
step consts st@(St rank feat img layers lastDense notes) (ix, cur, (n, lastIx)) = do
  unless (nDomain n `elem` ["", "ai.onnx"]) $ Left (describe n ++ ": domain '" ++ nDomain n ++ "' not supported")
  unless (cur `elem` take 1 (nIns n) || nOp n == "Add") $
    Left (describe n ++ ": the data must be the first input")
  case nOp n of
    "Gemm" -> do
      when (attrI "transA" 0 /= 0) $ Left (describe n ++ ": transA = 1 not supported")
      b <- constIn 1
      (nIn, nOut, w) <- case tDims b of
        [r, c]
          | attrI "transB" 0 /= 0 -> Right (c, r, tVals b)
          | otherwise -> Right (r, c, transposeVals r c (tVals b))
        ds -> Left (describe n ++ ": weight shape " ++ show ds ++ " is not 2-D")
      bias <- case drop 2 (nIns n) of
        c : _ | not (null c) -> constIn 2 >>= broadcast nOut >>= Right . U.map (* attrF "beta" 1)
        _ -> Right (U.replicate nOut 0)
      dense nIn nOut (U.map (* attrF "alpha" 1) w) bias
    "MatMul" -> do
      b <- constIn 1
      case tDims b of
        [r, c] -> dense r c (transposeVals r c (tVals b)) (U.replicate c 0)
        ds -> Left (describe n ++ ": weight shape " ++ show ds ++ " is not 2-D")
    "Add" -> do
      other <- case filter (/= cur) (nIns n) of
        [o] | length (nIns n) == 2 -> Right o
        _ -> Left (describe n ++ ": expected the data plus one constant")
      t <- maybe (Left (describe n ++ ": '" ++ other ++ "' is not a constant")) Right (M.lookup other consts)
      case layers of
        ODense l : ls | lastDense -> do
          v <- broadcast (lOut l) t
          Right (St rank feat img (ODense l {lB = U.zipWith (+) (lB l) v} : ls) True notes)
        _ -> Left (describe n ++ ": Add is only supported as the bias of a dense layer")
    "Relu" -> case layers of
      ODense l : _ | not lastDense, lAct l == ReLU -> Right st -- Relu after Relu
      OConv c : _ | not lastDense, cAct c == ReLU -> Right st
      _ -> afterDense ReLU
    "LeakyRelu" -> do
      let alpha = attrF "alpha" 0.01
      case [k | k <- [1 .. 15], alpha == 1 / 2 ^ k] of
        [k] -> afterDense (LeakyReLU k)
        _ -> Left (describe n ++ ": alpha = " ++ show alpha ++ " is not 2^-k (k = 1..15)")
    "Sigmoid" -> afterDense Sigmoid
    "Tanh" -> afterDense Tanh
    "Flatten"
      | attrI "axis" 1 == 1 -> Right (St 2 feat Nothing layers False notes)
      | otherwise -> Left (describe n ++ ": only axis = 1 is supported")
    "Reshape" -> do
      shape <- map round . U.toList . tVals <$> constIn 1
      case shape :: [Int] of
        [a, k] | a `elem` [-1, 0, 1], k == -1 || Just k == feat -> Right (St 2 feat Nothing layers False notes)
        [a, c, h, w]
          | a `elem` [-1, 0, 1], all (> 0) [c, h, w], maybe True (== c * h * w) feat ->
              Right (St 4 (Just (c * h * w)) (Just (c, h, w)) layers False notes)
        _ -> Left (describe n ++ ": only a reshape to [batch, features] or [batch, C, H, W] is supported, not " ++ show shape)
    "Conv" -> do
      (c, h, w) <- image
      let g = attrI "group" 1
      unless (g >= 1 && c `mod` g == 0) $
        Left (describe n ++ ": group " ++ show g ++ " does not divide the " ++ show c ++ " input channels")
      wt <- constIn 1
      (o, k) <- case tDims wt of
        [o, c', k, k'] | c' * g == c, k == k', o `mod` g == 0 -> Right (o, k)
        ds -> Left (describe n ++ ": weight shape " ++ show ds ++ " does not fit a " ++ show (c, h, w) ++ " image with a square kernel"
                    ++ (if g > 1 then " and group " ++ show g ++ " (O divisible by it, C/" ++ show g ++ " input channels each)" else ""))
      checkInts "kernel_shape" [k, k] [k, k]
      checkInts "strides" [1, 1] [1, 1]
      checkInts "dilations" [1, 1] [1, 1]
      p <- convPad k
      unless (k <= min h w + 2 * p) $
        Left (describe n ++ ": kernel " ++ show k ++ " larger than the padded " ++ show (h + 2 * p) ++ "x" ++ show (w + 2 * p) ++ " image")
      bias <- case drop 2 (nIns n) of
        b : _ | not (null b) -> constIn 2 >>= broadcast o
        _ -> Right (U.replicate o 0)
      let (h', w') = (h + 2 * p - k + 1, w + 2 * p - k + 1)
      Right (St 4 (Just (o * h' * w')) (Just (o, h', w')) (OConv (Conv c h w o k p g Linear (tVals wt) bias) : layers) True notes)
    "MaxPool" -> do
      (c, h, w) <- image
      k <- case lookup "kernel_shape" (nAttrs n) of
        Just (AInts [k, k']) | k == k', k >= 1, k <= min h w -> Right k
        _ -> Left (describe n ++ ": only a square kernel_shape is supported")
      checkInts "strides" [1, 1] [k, k]
      checkInts "dilations" [1, 1] [1, 1]
      checkInts "pads" [0, 0, 0, 0] [0, 0, 0, 0]
      unless (attrI "ceil_mode" 0 == 0) $ Left (describe n ++ ": ceil_mode = 1 not supported")
      unless (attrS "auto_pad" "NOTSET" `elem` ["NOTSET", "VALID"]) $ Left (describe n ++ ": auto_pad " ++ attrS "auto_pad" "" ++ " not supported (no padding)")
      when (length (filter (not . null) (nOuts n)) > 1) $ Left (describe n ++ ": the Indices output is not supported")
      let (h', w') = (h `div` k, w `div` k)
      Right (St 4 (Just (c * h' * w')) (Just (c, h', w')) (OPool c h w k : layers) False notes)
    "Identity" -> Right st
    "Dropout" -> Right st
    op
      | op `elem` ["Softmax", "LogSoftmax"] ->
          if ix == lastIx
            then Right (St rank feat img layers False (("dropped " ++ describe n ++ " at the output (argmax unchanged; the hardware returns logits)") : notes))
            else Left (describe n ++ ": only supported as the last node")
      | otherwise ->
          Left (describe n ++ ": operator not supported (supported: Gemm, MatMul, Add, Relu, LeakyRelu with alpha 2^-k, Sigmoid, Tanh, Conv, MaxPool, Flatten, Reshape, Identity, Dropout, final Softmax/LogSoftmax)")
  where
    afterDense act = case layers of
      ODense l : ls | lastDense -> Right (St rank feat img (ODense l {lAct = act} : ls) False notes)
      OConv c : ls | lastDense -> Right (St rank feat img (OConv c {cAct = act} : ls) False notes)
      _ -> Left (describe n ++ ": an activation is only supported directly after a dense layer or convolution")
    -- Conv padding: the same p < k on all four sides, from pads or auto_pad
    convPad k = case (attrS "auto_pad" "NOTSET", lookup "pads" (nAttrs n)) of
      (ap, Just (AInts ps)) | ap `elem` ["NOTSET", "VALID"] -> case ps of
        [a, b, c', d] | all (== a) [b, c', d], a >= 0, a < k -> Right a
        _ -> Left (describe n ++ ": pads " ++ show ps ++ " not supported (only the same p < " ++ show k ++ " on all four sides)")
      ("NOTSET", Nothing) -> Right 0
      ("VALID", Nothing) -> Right 0
      (ap, Nothing)
        | ap `elem` ["SAME_UPPER", "SAME_LOWER"], odd k -> Right ((k - 1) `div` 2)
        | ap `elem` ["SAME_UPPER", "SAME_LOWER"] -> Left (describe n ++ ": auto_pad " ++ ap ++ " with an even kernel pads unevenly (not supported)")
      (ap, _) -> Left (describe n ++ ": auto_pad " ++ ap ++ " not supported")
    image = case img of
      Just i | rank == 4 -> Right i
      _ -> Left (describe n ++ ": needs an image [batch, C, H, W] of known size (rank " ++ show rank ++ ")")
    -- an ints attribute: absent means its default; it must equal want
    checkInts k def want =
      let v = case lookup k (nAttrs n) of Just (AInts xs) -> xs; _ -> def
       in unless (v == want) $ Left (describe n ++ ": " ++ k ++ " " ++ show v ++ " not supported (only " ++ show want ++ ")")
    attrI k d = case lookup k (nAttrs n) of Just (AInt v) -> v; _ -> d
    attrF k d = case lookup k (nAttrs n) of Just (AFloat v) -> v; _ -> d
    attrS k d = case lookup k (nAttrs n) of Just (AStr v) -> v; _ -> d
    constIn i = case drop i (nIns n) of
      name : _ | not (null name) ->
        maybe (Left (describe n ++ ": input '" ++ name ++ "' is not a constant (only constant weights are supported)")) Right (M.lookup name consts)
      _ -> Left (describe n ++ ": missing input " ++ show i)
    broadcast k t = case tDims t of
      ds | product ds == 1 -> Right (U.replicate k (U.head (tVals t)))
      [m] | m == k -> Right (tVals t)
      [1, m] | m == k -> Right (tVals t)
      ds -> Left (describe n ++ ": bias shape " ++ show ds ++ " does not fit " ++ show k ++ " outputs")
    dense nIn nOut w b = do
      when (rank /= 2) $ Left (describe n ++ ": dense layer on a rank-" ++ show rank ++ " value (Flatten first)")
      case feat of
        Just f | f /= nIn -> Left (describe n ++ ": " ++ show nIn ++ " inputs, but the value has " ++ show f ++ " features")
        _ -> Right ()
      Right (St 2 (Just nOut) Nothing (ODense (Layer nIn nOut Linear w b) : layers) True notes)

-- | Row-major [r, c] -> row-major [c, r] (input-major MatMul weights to the
-- output-major order of 'Layer').
transposeVals :: Int -> Int -> U.Vector Double -> U.Vector Double
transposeVals r c v = U.generate (r * c) (\k -> let (o, i) = k `divMod` r in v U.! (i * c + o))
