-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | Quantization to Q(B-f).f and the integer reference model of the
-- hardware. The definition of fixfold's arithmetic (docs/formats.md,
-- section 1); clash/src/Blocks/Fixed.hs and c/fixfold_ops.h follow it:
--
-- > acc    = (bias << f) + sum_i x[i] * w[o][i]      (exact)
-- > result = saturateB (acc >> f)                    (arithmetic shift = floor)
-- > result = activation result
--
-- Values are B bits wide ('Fmt', default 16). The last operator with
-- multipliers saturates to 16 bits instead, so the outputs keep the range
-- an argmax needs when B < 16 (the same as B for B = 16).
--
-- A convolution computes the same per output pixel (sum over C x K x K, or
-- over the C/G channels of the output's group with G groups; inputs outside
-- the image are 0: zero padding), max
-- pooling takes the maximum of the integers ('QOp', 'forwardNet').
module Gen.Quant
  ( Fmt (..)
  , q16
  , fmtName
  , fmtProblem
  , inRange
  , QLayer (..)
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
  , fmtWords
  , fnv16
  , satB
  ) where

import Data.Bits (shiftL, shiftR, xor, (.&.))
import Data.Word (Word32)
import qualified Data.Vector.Unboxed as U

import Onnx.Chain (Act (..), Conv (..), Layer (..), Op (..))

-- | The number format: values of 'fmtBits' bits with 'fmtFrac' fractional
-- bits, Q(B-f).f.
data Fmt = Fmt
  { fmtBits :: !Int -- ^ B, 2 .. 16
  , fmtFrac :: !Int -- ^ f, 0 .. B
  }
  deriving (Eq, Show)

-- | The 16-bit format Q(16-f).f.
q16 :: Int -> Fmt
q16 = Fmt 16

-- | \"Q4.4\" and so on.
fmtName :: Fmt -> String
fmtName (Fmt b f) = "Q" ++ show (b - f) ++ "." ++ show f

-- | Why a format is not supported, if it is not.
fmtProblem :: Fmt -> Maybe String
fmtProblem (Fmt b f)
  | b < 2 || b > 16 = Just ("--bits must be 2 .. 16, not " ++ show b)
  | f < 0 || f > b = Just ("--frac must be 0 .. bits (" ++ show b ++ "), not " ++ show f)
  | otherwise = Nothing

-- | Saturate to B bits.
satB :: Int -> Int -> Int
satB b = max (negate (2 ^ (b - 1))) . min (2 ^ (b - 1) - 1)

-- | A raw value in the format's range (an input of the network).
inRange :: Fmt -> Int -> Bool
inRange (Fmt b _) v = satB b v == v

data QLayer = QLayer
  { qIn  :: !Int
  , qOut :: !Int
  , qAct :: !Act
  , qW   :: !(U.Vector Int) -- ^ output-major, raw values
  , qB   :: !(U.Vector Int)
  }
  deriving (Show)

-- | A quantized convolution (see 'Onnx.Chain.Conv').
data QConv = QConv
  { qcC, qcH, qcW, qcO, qcK :: !Int
  , qcP   :: !Int -- ^ zero padding on every side
  , qcG   :: !Int -- ^ groups ('Onnx.Chain.cG')
  , qcAct :: !Act
  , qcW_  :: !(U.Vector Int) -- ^ O x (C/G) x K x K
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

quantizeNet :: Fmt -> [Op] -> [QOp]
quantizeNet f = map q
  where
    q (ODense l) = QDense (quantizeLayer f l)
    q (OConv c) = QConvOp (QConv (cC c) (cH c) (cW c) (cO c) (cK c) (cP c) (cG c) (cAct c) (U.map (toFixed f) (cWt c)) (U.map (toFixed f) (cB c)))
    q (OPool c h w k) = QPool c h w k

-- | The network of operators on one input vector (raw values; images
-- channel-major), bit-exact with the hardware. Every operator with
-- multipliers saturates to B bits, the last one to 16 bits.
forwardNet :: Fmt -> [QOp] -> U.Vector Int -> U.Vector Int
forwardNet fmt@(Fmt bits f) ops x0 = foldl op x0 (zip [0 :: Int ..] ops)
  where
    lastMac = last ((-1) : [i | (i, o) <- zip [0 ..] ops, hasMac o])
    hasMac o = case o of QPool {} -> False; _ -> True
    sat li = satB (if li == lastMac then 16 else bits)
    op x (li, QDense l) = forwardWith (sat li) fmt [l] x
    op x (li, QConvOp cv@(QConv c h w o k p g act wt b)) =
      let (h', w') = (convOutH cv, convOutW cv)
          cg = c `div` g -- input channels per group
       in U.generate (o * h' * w') $ \ix ->
            let (oc, r) = ix `divMod` (h' * w')
                (y, xx) = r `divMod` w'
                c0 = (oc `div` (o `div` g)) * cg -- first input channel of oc's group
                -- input (ci, yy, xi) of the unpadded image; 0 outside it
                px ci yy xi
                  | yy < 0 || yy >= h || xi < 0 || xi >= w = 0
                  | otherwise = U.unsafeIndex x ((ci * h + yy) * w + xi)
                acc = sum [ U.unsafeIndex wt (((oc * cg + ci) * k + i) * k + j) * px (c0 + ci) (y + i - p) (xx + j - p)
                          | ci <- [0 .. cg - 1], i <- [0 .. k - 1], j <- [0 .. k - 1] ]
             in activate fmt act (sat li (((U.unsafeIndex b oc `shiftL` f) + acc) `shiftR` f))
    op x (_, QPool c h w k) =
      let (h', w') = (h `div` k, w `div` k)
       in U.generate (c * h' * w') $ \ix ->
            let (ci, r) = ix `divMod` (h' * w')
                (y, xx) = r `divMod` w'
             in maximum [U.unsafeIndex x ((ci * h + y * k + i) * w + xx * k + j) | i <- [0 .. k - 1], j <- [0 .. k - 1]]

-- | Round to nearest (ties up) and saturate to B bits: @floor (x * 2^f + 0.5)@.
toFixed :: Fmt -> Double -> Int
toFixed (Fmt b f) x
  | isNaN x = 0
  | otherwise = satB b (floor (min 1e9 (max (-1e9) (x * 2 ^^ f + 0.5))))

quantize :: Fmt -> [Layer] -> [QLayer]
quantize f = map (quantizeLayer f)

quantizeLayer :: Fmt -> Layer -> QLayer
quantizeLayer f l = QLayer (lIn l) (lOut l) (lAct l) (U.map (toFixed f) (lW l)) (U.map (toFixed f) (lB l))

-- | A dense chain on one input vector (raw values), bit-exact with the
-- hardware: as 'forwardNet' (the last layer saturates to 16 bits).
forward :: Fmt -> [QLayer] -> U.Vector Int -> U.Vector Int
forward fmt layers = forwardNet fmt (map QDense layers)

-- | Dense layers, every one saturating with the given function.
forwardWith :: (Int -> Int) -> Fmt -> [QLayer] -> U.Vector Int -> U.Vector Int
forwardWith sat fmt@(Fmt _ f) layers x0 = foldl layer x0 layers
  where
    layer x (QLayer nIn nOut act w b) =
      U.generate nOut $ \o ->
        let row = U.unsafeSlice (o * nIn) nIn w
         in activate fmt act (sat (((U.unsafeIndex b o `shiftL` f) + U.sum (U.zipWith (*) row x)) `shiftR` f))

activate :: Fmt -> Act -> Int -> Int
activate _ Linear r = r
activate _ ReLU r = max 0 r
activate _ (LeakyReLU k) r = if r < 0 then r `shiftR` k else r
activate fmt a r = case actTable fmt a of
  Just t -> U.unsafeIndex t (actIndex (fmtFrac fmt) r)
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
-- reference uses these integers, not its own exp. The entries saturate to
-- B bits (sigmoid's 1.0 in Q1.7, for instance).
actTable :: Fmt -> Act -> Maybe (U.Vector Int)
actTable (Fmt b f) a = sat <$> case a of
  Sigmoid -> Just (tables !! idx f !! 0)
  Tanh -> Just (tables !! idx f !! 1)
  _ -> Nothing
  where
    idx = max 0 . min 16
    sat t = if b == 16 then t else U.map (satB b) t

-- | Both tables for every f = 0 .. 16, 16 bits (computed once, on first use).
-- Saturating these to B bits equals quantizing to B bits directly.
tables :: [[U.Vector Int]]
tables = [[mk f (\x -> 1 / (1 + exp (negate x))), mk f tanh] | f <- [0 .. 16]]
  where
    mk f g = U.generate actTableSize (\i -> toFixed (q16 f) (g (-8 + (fromIntegral i + 0.5) / 64)))

-- | The network hash of a dense chain (docs/formats.md, section 2: FNV-1a
-- over format, shapes, activations and all parameters, 16 bit each, low
-- byte first). Equal hashes mean that two programs read the model into the
-- same quantized network.
netHash :: Fmt -> [QLayer] -> Word32
netHash fmt layers = U.foldl' step 2166136261 (U.fromList allWords)
  where
    allWords =
      fmtWords fmt ++ concat [[qIn l, qOut l, actCode (qAct l)] ++ U.toList (qW l) ++ U.toList (qB l) | l <- layers]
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
-- activation, ...; with groups G > 1: 0x8C03, C, H, W, O, K, p, G, activation,
-- ...), a pooling 0x8B01, C, H, W, K, so the hash changes with every shape,
-- parameter and the operator order.
netHashOps :: Fmt -> [QOp] -> Word32
netHashOps fmt ops = U.foldl' fnv16 2166136261 (U.fromList (fmtWords fmt ++ concatMap ws ops))
  where
    ws (QDense l) = [qIn l, qOut l, actCode (qAct l)] ++ U.toList (qW l) ++ U.toList (qB l)
    ws (QConvOp (QConv c h w o k p g act wt b))
      | g > 1 = [0x8C03, c, h, w, o, k, p, g, actCode act] ++ U.toList wt ++ U.toList b
      | p == 0 = [0x8C01, c, h, w, o, k, actCode act] ++ U.toList wt ++ U.toList b
      | otherwise = [0x8C02, c, h, w, o, k, p, actCode act] ++ U.toList wt ++ U.toList b
    ws (QPool c h w k) = [0x8B01, c, h, w, k]

-- | The format's words at the start of the hash: f for 16 bits (as before
-- there was a B), 0x8F00 + B and f otherwise. The first word of a 16-bit
-- format is at most 16, so the two never start alike.
fmtWords :: Fmt -> [Int]
fmtWords (Fmt b f)
  | b == 16 = [f]
  | otherwise = [0x8F00 + b, f]

-- | FNV-1a step over the low 16 bits of a value, low byte first.
fnv16 :: Word32 -> Int -> Word32
fnv16 h v =
  let byte k = fromIntegral ((v `shiftR` (8 * k)) .&. 0xFF) :: Word32
   in foldl (\acc k -> (acc `xor` byte k) * 16777619) h [0, 1]
