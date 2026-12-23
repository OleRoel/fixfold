-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | ONNX model as a plain Haskell value: the whole graph, not just a chain.
--
-- The graph is kept as a general DAG; 'Onnx.Chain' turns it into a chain
-- of operators. Field numbers are from onnx/onnx.proto.
module Onnx.Model
  ( Model (..)
  , Graph (..)
  , Node (..)
  , Attr (..)
  , Tensor (..)
  , Shape
  , readModel
  , parseModel
  , describe
  ) where

import Control.Monad (unless, when)
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as BC
import Data.Int (Int32)
import qualified Data.Map.Strict as M
import qualified Data.Vector.Unboxed as U

import Onnx.Proto

-- | Tensor shape; 'Nothing' for a symbolic dimension (e.g. the batch size).
type Shape = [Maybe Int]

data Tensor = Tensor {tDims :: [Int], tVals :: U.Vector Double}

data Attr
  = AInt Int
  | AFloat Double
  | AInts [Int]
  | AFloats [Double]
  | AStr String
  | ATensor Tensor
  | AOther

data Node = Node
  { nOp     :: String
  , nDomain :: String
  , nName   :: String
  , nIns    :: [String] -- ^ "" marks an omitted optional input
  , nOuts   :: [String]
  , nAttrs  :: [(String, Attr)]
  }

data Graph = Graph
  { gNodes     :: [Node] -- ^ topologically sorted (required by ONNX)
  , gInits     :: M.Map String Tensor -- ^ initializers and Constant node outputs
  , gInputs    :: [(String, Maybe Shape)] -- ^ graph inputs that are not initializers
  , gOutputs   :: [(String, Maybe Shape)]
  , gValueInfo :: M.Map String (Maybe Shape) -- ^ shapes of intermediate values, if stored
  }

data Model = Model
  { mProducer :: String
  , mOpsets   :: [(String, Int)] -- ^ (domain, version); "" is the default domain
  , mMeta     :: [(String, String)]
  , mGraph    :: Graph
  }

readModel :: FilePath -> IO Model
readModel path = do
  bs <- B.readFile path
  either (\e -> ioError (userError (path ++ ": " ++ e))) pure (parseModel bs)

describe :: Node -> String
describe n = nOp n ++ (if null (nName n) then "" else " '" ++ nName n ++ "'")

-- ---------------------------------------------------------------------------
-- Messages
-- ---------------------------------------------------------------------------

-- | ModelProto: producer_name 2, producer_version 3, graph 7, opset_import 8,
-- metadata_props 14. GraphProto: node 1, initializer 5, input 11, output 12,
-- value_info 13, sparse_initializer 15.
parseModel :: B.ByteString -> Either String Model
parseModel bs = do
  model <- decodeMsg bs
  graph <- msgsOf 7 model >>= \gs -> case gs of
    [g] -> Right g
    _ -> Left "expected exactly one graph (is this an ONNX model file?)"
  opsets <- map (\o -> (strOf 1 o, intOf 2 0 o)) <$> msgsOf 8 model
  meta <- map (\p -> (strOf 1 p, strOf 2 p)) <$> msgsOf 14 model
  nodes <- msgsOf 1 graph >>= mapM decodeNode
  inits <- msgsOf 5 graph >>= mapM (\t -> (,) (strOf 8 t) <$> decodeTensor t)
  inputs <- msgsOf 11 graph >>= mapM decodeValueInfo
  outputs <- msgsOf 12 graph >>= mapM decodeValueInfo
  vinfo <- msgsOf 13 graph >>= mapM decodeValueInfo
  unless (null (bytesOf 15 graph)) $ Left "sparse initializers are not supported"
  let (constNodes, compute) = (filter ((== "Constant") . nOp) nodes, filter ((/= "Constant") . nOp) nodes)
  constVals <- mapM (\n -> (,) (firstOut n) <$> constValue n) constNodes
  let consts = M.fromList (inits ++ constVals)
  Right
    Model
      { mProducer = unwords (filter (not . null) [strOf 2 model, strOf 3 model])
      , mOpsets = opsets
      , mMeta = meta
      , mGraph =
          Graph
            { gNodes = compute
            , gInits = consts
            , gInputs = [i | i@(n, _) <- inputs, not (M.member n consts)]
            , gOutputs = outputs
            , gValueInfo = M.fromList vinfo
            }
      }
  where
    firstOut n = case nOuts n of o : _ -> o; [] -> ""

-- TensorProto: dims 1, data_type 2, float_data 4, int32_data 5,
-- int64_data 7, name 8, raw_data 9, double_data 10, uint64_data 11, data_location 14.
decodeTensor :: Msg -> Either String Tensor
decodeTensor m = do
  dims <- intsOf 1 m
  let ctx = "tensor '" ++ strOf 8 m ++ "'"
      dtype = intOf 2 0 m
  when (intOf 14 0 m == 1) $
    Left (ctx ++ ": external data is not supported (export with external_data=False)")
  vals <- case (dtype, bytesOf 9 m) of
    (1, r : _) -> Right (map f32 (leWords 4 r))
    (11, r : _) -> Right (map f64 (leWords 8 r))
    (6, r : _) -> Right [fromIntegral (fromIntegral w :: Int32) | w <- leWords 4 r]
    (7, r : _) -> Right (map (fromIntegral . toInt) (leWords 8 r))
    (13, r : _) -> Right (map fromIntegral (leWords 8 r))
    (1, []) -> realsOf 4 4 m
    (11, []) -> realsOf 8 10 m
    (6, []) -> map fromIntegral <$> intsOf 5 m
    (7, []) -> map fromIntegral <$> intsOf 7 m
    (13, []) -> map fromIntegral <$> intsOf 11 m
    _ -> Left (ctx ++ ": data type " ++ show dtype ++ " not supported (float, double, int32, int64, uint64)")
  unless (length vals == product dims) $
    Left (ctx ++ ": " ++ show (length vals) ++ " values for shape " ++ show dims)
  Right (Tensor dims (U.fromList vals))

-- AttributeProto: name 1, f 2, i 3, s 4, t 5, floats 7, ints 8, type 20.
decodeAttr :: Msg -> Either String (String, Attr)
decodeAttr m = do
  a <- case intOf 20 0 m of
    1 -> Right (AFloat (case [w | (2, WFixed32 w) <- m] of [] -> 0; ws -> f32 (fromIntegral (last ws))))
    2 -> Right (AInt (intOf 3 0 m))
    3 -> Right (AStr (strOf 4 m))
    4 -> case bytesOf 5 m of
      [] -> Left ("attribute '" ++ strOf 1 m ++ "': no tensor")
      bs -> ATensor <$> (decodeMsg (last bs) >>= decodeTensor)
    6 -> AFloats <$> realsOf 4 7 m
    7 -> AInts <$> intsOf 8 m
    _ -> Right AOther
  Right (strOf 1 m, a)

-- NodeProto: input 1, output 2, name 3, op_type 4, attribute 5, domain 7.
decodeNode :: Msg -> Either String Node
decodeNode m = do
  attrs <- msgsOf 5 m >>= mapM decodeAttr
  Right
    Node
      { nOp = strOf 4 m
      , nDomain = strOf 7 m
      , nName = strOf 3 m
      , nIns = map BC.unpack (bytesOf 1 m)
      , nOuts = map BC.unpack (bytesOf 2 m)
      , nAttrs = attrs
      }

-- | ValueInfoProto (name 1, type 2) -> name and shape, if given
-- (TypeProto.tensor_type 1 -> shape 2 -> dim 1 -> dim_value 1).
decodeValueInfo :: Msg -> Either String (String, Maybe Shape)
decodeValueInfo m = do
  shape <- firstMsg 2 m `andThen` firstMsg 1 `andThen` firstMsg 2
  dims <- maybe (Right Nothing) (fmap (Just . map dimOf) . msgsOf 1) shape
  Right (strOf 1 m, dims)
  where
    firstMsg n x = (\ms -> case ms of [] -> Nothing; y : _ -> Just y) <$> msgsOf n x
    andThen e k = e >>= maybe (Right Nothing) k
    dimOf d = case [v | (1, WVarint v) <- d] of
      [] -> Nothing
      vs -> Just (toInt (last vs))

constValue :: Node -> Either String Tensor
constValue n = case nAttrs n of
  [("value", ATensor t)] -> Right t
  [("value_float", AFloat x)] -> Right (Tensor [] (U.singleton x))
  [("value_floats", AFloats xs)] -> Right (Tensor [length xs] (U.fromList xs))
  [("value_int", AInt x)] -> Right (Tensor [] (U.singleton (fromIntegral x)))
  [("value_ints", AInts xs)] -> Right (Tensor [length xs] (U.fromList (map fromIntegral xs)))
  _ -> Left (describe n ++ ": unsupported Constant form")
