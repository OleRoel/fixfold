-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | Quantization to Q(16-f).f and the integer reference model of the
-- hardware. The definition of fixfold's arithmetic (docs/formats.md,
-- section 1); clash/src/Blocks/Fixed.hs and c/fixfold_ops.h follow it:
--
-- > acc    = (bias << f) + sum_i x[i] * w[o][i]      (exact)
-- > result = saturate16 (acc >> f)                   (arithmetic shift = floor)
-- > result = activation result
--
-- A convolution computes the same per output pixel (sum over C x K x K,
-- inputs outside the image are 0: zero padding), max
-- pooling takes the maximum of the integers ('QOp', 'forwardNet').
module Gen.Quant
  ( QLayer (..)
  , QConv (..)
  , QOp (..)
  , qOpIn
  , qOpOut
  , convOutH
  , convOutW
  , toFixed
  , quantize
  , quantizeNet
  , forward
  , forwardNet
  , activate
  , actTable
  , actTableSize
  , actIndex
  , netHash
  , netHashOps
  ) where

import Data.Bits (shiftL, shiftR, xor, (.&.))
import Data.Word (Word32)
import qualified Data.Vector.Unboxed as U

import Onnx.Chain (Act (..), Conv (..), Layer (..), Op (..))

data QLayer = QLayer
  { qIn  :: !Int
  , qOut :: !Int
  , qAct :: !Act
  , qW   :: !(U.Vector Int) -- ^ output-major, raw 16-bit values
  , qB   :: !(U.Vector Int)
  }
  deriving (Show)

-- | A quantized convolution (see 'Onnx.Chain.Conv').
data QConv = QConv
  { qcC, qcH, qcW, qcO, qcK :: !Int
  , qcP   :: !Int -- ^ zero padding on every side
  , qcAct :: !Act
  , qcW_  :: !(U.Vector Int) -- ^ O x C x K x K
  , qcB   :: !(U.Vector Int)
  }
  deriving (Show)

data QOp
  = QDense !QLayer
  | QConvOp !QConv
  | QPool !Int !Int !Int !Int -- ^ C H W, kernel = stride K
  deriving (Show)

qOpIn :: QOp -> Int
qOpIn (QDense l) = qIn l
qOpIn (QConvOp c) = qcC c * qcH c * qcW c
qOpIn (QPool c h w _) = c * h * w

qOpOut :: QOp -> Int
qOpOut (QDense l) = qOut l
qOpOut (QConvOp c) = qcO c * convOutH c * convOutW c
qOpOut (QPool c h w k) = c * (h `div` k) * (w `div` k)

-- | Output rows and columns of a convolution.
convOutH, convOutW :: QConv -> Int
convOutH c = qcH c + 2 * qcP c - qcK c + 1
convOutW c = qcW c + 2 * qcP c - qcK c + 1

quantizeNet :: Int -> [Op] -> [QOp]
quantizeNet f = map q
  where
    q (ODense l) = QDense (quantizeLayer f l)
    q (OConv c) = QConvOp (QConv (cC c) (cH c) (cW c) (cO c) (cK c) (cP c) (cAct c) (U.map (toFixed f) (cWt c)) (U.map (toFixed f) (cB c)))
    q (OPool c h w k) = QPool c h w k

-- | The network of operators on one input vector (raw 16-bit values;
-- images channel-major), bit-exact with the hardware.
forwardNet :: Int -> [QOp] -> U.Vector Int -> U.Vector Int
forwardNet f ops x0 = foldl op x0 ops
  where
    op x (QDense l) = forward f [l] x
    op x (QConvOp cv@(QConv c h w o k p act wt b)) =
      let (h', w') = (convOutH cv, convOutW cv)
       in U.generate (o * h' * w') $ \ix ->
            let (oc, r) = ix `divMod` (h' * w')
                (y, xx) = r `divMod` w'
                -- input (ci, yy, xi) of the unpadded image; 0 outside it
                px ci yy xi
                  | yy < 0 || yy >= h || xi < 0 || xi >= w = 0
                  | otherwise = U.unsafeIndex x ((ci * h + yy) * w + xi)
                acc = sum [ U.unsafeIndex wt (((oc * c + ci) * k + i) * k + j) * px ci (y + i - p) (xx + j - p)
                          | ci <- [0 .. c - 1], i <- [0 .. k - 1], j <- [0 .. k - 1] ]
             in activate f act (sat16 (((U.unsafeIndex b oc `shiftL` f) + acc) `shiftR` f))
    op x (QPool c h w k) =
      let (h', w') = (h `div` k, w `div` k)
       in U.generate (c * h' * w') $ \ix ->
            let (ci, r) = ix `divMod` (h' * w')
                (y, xx) = r `divMod` w'
             in maximum [U.unsafeIndex x ((ci * h + y * k + i) * w + xx * k + j) | i <- [0 .. k - 1], j <- [0 .. k - 1]]

sat16 :: Int -> Int
sat16 = max (-32768) . min 32767

-- | Round to nearest (ties up) and saturate: @floor (x * 2^f + 0.5)@.
toFixed :: Int -> Double -> Int
toFixed f x
  | isNaN x = 0
  | otherwise = sat16 (floor (min 1e9 (max (-1e9) (x * 2 ^^ f + 0.5))))

quantize :: Int -> [Layer] -> [QLayer]
quantize f = map (quantizeLayer f)

quantizeLayer :: Int -> Layer -> QLayer
quantizeLayer f l = QLayer (lIn l) (lOut l) (lAct l) (U.map (toFixed f) (lW l)) (U.map (toFixed f) (lB l))

-- | The network on one input vector (raw 16-bit values), bit-exact with the
-- hardware.
forward :: Int -> [QLayer] -> U.Vector Int -> U.Vector Int
forward f layers x0 = foldl layer x0 layers
  where
    layer x (QLayer nIn nOut act w b) =
      U.generate nOut $ \o ->
        let row = U.unsafeSlice (o * nIn) nIn w
         in activate f act (sat16 (((U.unsafeIndex b o `shiftL` f) + U.sum (U.zipWith (*) row x)) `shiftR` f))

activate :: Int -> Act -> Int -> Int
activate _ Linear r = r
activate _ ReLU r = max 0 r
activate _ (LeakyReLU k) r = if r < 0 then r `shiftR` k else r
activate f a r = case actTable f a of
  Just t -> U.unsafeIndex t (actIndex f r)
  Nothing -> error "activate: no table"

-- | Entries of a table activation (Sigmoid, Tanh): the inputs [-8, 8) in steps of 1/64.
actTableSize :: Int
actTableSize = 1024

-- | Table entry of a raw input r (f fractional bits): r clamped to [-8, 8),
-- then (r + 8) in steps of 1/64. Blocks.Act.lutAct and the C target
-- compute the same index.
actIndex :: Int -> Int -> Int
actIndex f r =
  let one = 2 ^ f :: Int
      off = max 0 (min (16 * one - 1) (r + 8 * one))
   in if f >= 6 then off `shiftR` (f - 6) else off `shiftL` (6 - f)

-- | The table of a table activation, in the network's Q format: entry i is
-- @toFixed f (g (-8 + (i + 1/2) / 64))@, g the real function at the middle
-- of the entry's interval. Both functions change by at most 1/64 over an
-- interval, so an entry is within one LSB of g at every input it covers
-- (Q8.8). The generator writes the table into network.qnet, so every
-- reference uses these integers, not its own exp.
actTable :: Int -> Act -> Maybe (U.Vector Int)
actTable f a = case a of
  Sigmoid -> Just (tables !! idx f !! 0)
  Tanh -> Just (tables !! idx f !! 1)
  _ -> Nothing
  where
    idx = max 0 . min 16

-- | Both tables for every f = 0 .. 16 (computed once, on first use).
tables :: [[U.Vector Int]]
tables = [[mk f (\x -> 1 / (1 + exp (negate x))), mk f tanh] | f <- [0 .. 16]]
  where
    mk f g = U.generate actTableSize (\i -> toFixed f (g (-8 + (fromIntegral i + 0.5) / 64)))

-- | The network hash of a dense chain (docs/formats.md, section 2: FNV-1a
-- over format, shapes, activations and all parameters, 16 bit each, low
-- byte first). Equal hashes mean that two programs read the model into the
-- same quantized network.
netHash :: Int -> [QLayer] -> Word32
netHash f layers = U.foldl' step 2166136261 (U.fromList allWords)
  where
    allWords =
      f : concat [[qIn l, qOut l, actCode (qAct l)] ++ U.toList (qW l) ++ U.toList (qB l) | l <- layers]
    step :: Word32 -> Int -> Word32
    step h v =
      let byte k = fromIntegral ((v `shiftR` (8 * k)) .&. 0xFF) :: Word32
       in foldl (\acc k -> (acc `xor` byte k) * 16777619) h [0, 1]

actCode :: Act -> Int
actCode Linear = 0
actCode ReLU = 1
actCode (LeakyReLU k) = 0x100 + k
actCode Sigmoid = 2
actCode Tanh = 3

-- | The hash of a network of operators (docs/formats.md, section 2). A dense
-- chain hashes as 'netHash'; a convolution adds the words 0x8C01, C, H, W, O, K,
-- activation, weights, biases (with padding p > 0: 0x8C02, C, H, W, O, K, p,
-- activation, ...), a pooling 0x8B01, C, H, W, K, so the hash changes with
-- every shape, parameter and the operator order.
netHashOps :: Int -> [QOp] -> Word32
netHashOps f ops = U.foldl' fnv16 2166136261 (U.fromList (f : concatMap ws ops))
  where
    ws (QDense l) = [qIn l, qOut l, actCode (qAct l)] ++ U.toList (qW l) ++ U.toList (qB l)
    ws (QConvOp (QConv c h w o k p act wt b))
      | p == 0 = [0x8C01, c, h, w, o, k, actCode act] ++ U.toList wt ++ U.toList b
      | otherwise = [0x8C02, c, h, w, o, k, p, actCode act] ++ U.toList wt ++ U.toList b
    ws (QPool c h w k) = [0x8B01, c, h, w, k]

-- | FNV-1a step over the low 16 bits of a value, low byte first.
fnv16 :: Word32 -> Int -> Word32
fnv16 h v =
  let byte k = fromIntegral ((v `shiftR` (8 * k)) .&. 0xFF) :: Word32
   in foldl (\acc k -> (acc `xor` byte k) * 16777619) h [0, 1]
