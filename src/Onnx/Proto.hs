-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | Minimal protobuf wire-format decoder (no protoc / proto-lens needed).
--
-- A message is
-- decoded into its raw fields; the field accessors below pick and convert
-- them. Unknown fields are kept and simply ignored by the accessors.
module Onnx.Proto
  ( Wire (..)
  , Msg
  , decodeMsg
  , varint
  , leWord
  , leWords
  , toInt
  , f32
  , f64
  , bytesOf
  , msgsOf
  , strOf
  , intOf
  , intsOf
  , realsOf
  ) where

import Control.Monad (when)
import Data.Bifunctor (first)
import Data.Bits (shiftL, shiftR, testBit, (.&.), (.|.))
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as BC
import Data.Int (Int64)
import Data.Word (Word32, Word64)
import GHC.Float (castWord32ToFloat, castWord64ToDouble, float2Double)

data Wire = WVarint !Word64 | WFixed64 !Word64 | WBytes !B.ByteString | WFixed32 !Word32

-- | (field number, value) in file order; repeated fields appear repeatedly.
type Msg = [(Int, Wire)]

decodeMsg :: B.ByteString -> Either String Msg
decodeMsg bs
  | B.null bs = Right []
  | otherwise = do
      (key, r1) <- varint bs
      (v, r2) <- case key .&. 7 of
        0 -> first WVarint <$> varint r1
        1 -> fixed 8 (WFixed64 . leWord) r1
        2 -> do
          (n, r) <- varint r1
          let n' = fromIntegral n
          when (B.length r < n') (Left "truncated protobuf field")
          Right (WBytes (B.take n' r), B.drop n' r)
        5 -> fixed 4 (WFixed32 . fromIntegral . leWord) r1
        t -> Left ("unsupported protobuf wire type " ++ show t)
      ((fromIntegral (key `shiftR` 3), v) :) <$> decodeMsg r2
  where
    fixed n con r
      | B.length r < n = Left "truncated protobuf field"
      | otherwise = Right (con (B.take n r), B.drop n r)

varint :: B.ByteString -> Either String (Word64, B.ByteString)
varint = go 0 0
  where
    go !acc !sh bs = case B.uncons bs of
      Nothing -> Left "truncated varint"
      Just (b, r)
        | sh > 63 -> Left "varint too long"
        | otherwise ->
            let acc' = acc .|. (fromIntegral (b .&. 0x7f) `shiftL` sh)
             in if testBit b 7 then go acc' (sh + 7) r else Right (acc', r)

varints :: B.ByteString -> Either String [Word64]
varints b
  | B.null b = Right []
  | otherwise = do
      (v, r) <- varint b
      (v :) <$> varints r

-- | Little-endian unsigned integer from the given bytes.
leWord :: B.ByteString -> Word64
leWord = B.foldr (\b acc -> (acc `shiftL` 8) .|. fromIntegral b) 0

leWords :: Int -> B.ByteString -> [Word64]
leWords n b
  | B.length b < n = []
  | otherwise = leWord (B.take n b) : leWords n (B.drop n b)

toInt :: Word64 -> Int
toInt w = fromIntegral (fromIntegral w :: Int64)

f32 :: Word64 -> Double
f32 = float2Double . castWord32ToFloat . fromIntegral

f64 :: Word64 -> Double
f64 = castWord64ToDouble

bytesOf :: Int -> Msg -> [B.ByteString]
bytesOf n m = [b | (k, WBytes b) <- m, k == n]

msgsOf :: Int -> Msg -> Either String [Msg]
msgsOf n = mapM decodeMsg . bytesOf n

strOf :: Int -> Msg -> String
strOf n m = case bytesOf n m of
  [] -> ""
  bs -> BC.unpack (last bs)

intOf :: Int -> Int -> Msg -> Int
intOf n d m = case [v | (k, WVarint v) <- m, k == n] of
  [] -> d
  vs -> toInt (last vs)

-- | Repeated integer field, packed or not.
intsOf :: Int -> Msg -> Either String [Int]
intsOf n m = concat <$> mapM one [v | (k, v) <- m, k == n]
  where
    one (WVarint v) = Right [toInt v]
    one (WBytes b) = map toInt <$> varints b
    one _ = Left ("protobuf field " ++ show n ++ ": expected integers")

-- | Repeated float (4 bytes) or double (8 bytes) field, packed or not.
realsOf :: Int -> Int -> Msg -> Either String [Double]
realsOf size n m = concat <$> mapM one [v | (k, v) <- m, k == n]
  where
    conv = if size == 4 then f32 else f64
    one (WFixed32 w) | size == 4 = Right [f32 (fromIntegral w)]
    one (WFixed64 w) | size == 8 = Right [f64 w]
    one (WBytes b) = Right (map conv (leWords size b))
    one _ = Left ("protobuf field " ++ show n ++ ": expected reals")
