-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE TemplateHaskell #-}

-- | A C version of the quantized network, for processors (a Raspberry Pi, a
-- PC, a microcontroller; on AVR the constants go into flash, and with a
-- 16-bit @int@ the arrays must have at most 32,767 elements, which NAME.c
-- checks): the second compile target next to 'Gen.Clash',
-- from the same 'QOp's, bit-exact with 'Gen.Quant.forwardNet' and so with
-- the FPGA core. Three files (C11, no dependencies but the C library):
--
-- > NAME.h               NAME_INPUTS, NAME_OUTPUTS, NAME_FRAC, NAME_BITS, NAME_HASH, NAME_value
-- >                      (int8_t if B <= 8, else int16_t), and
-- >                      void NAME_forward (const NAME_value *in, int16_t *out);  raw Q values, ONNX order
-- >                      int  NAME_argmax (const int16_t *out);                first maximum, as the core
-- >                      (an @extern "C"@ block, so C++ can call it too)
-- > NAME.c               generated: the weights, the buffers, one call per operator
-- > fixfold_ops.h     hand-written: the operators (c/fixfold_ops.h, embedded here),
-- >                      plus FIXFOLD_OPS_HASH, which NAME.c checks: two networks in one
-- >                      directory from different fixfold versions fail to build instead
-- >                      of running on operators they were not generated for
--
-- The same split as the Clash target: hand-written blocks (there @clash/@,
-- here one C header) and a small generated part. The operators are
-- always-inlined functions; every call has constant shapes, so the C compiler
-- specialises the loops. The arithmetic (int64 accumulation, saturation, the
-- activations) is documented in the header.
--
-- The shapes are compile-time constants and the weights @static const@
-- arrays, so there is no parser, heap or size limit on the target. The
-- intermediate values live in static buffers: one call at a time.
--
-- Streamed ('renderC' with @stream@, @fixfold c --stream@): @int NAME_row (const
-- NAME_value *row, int16_t *out)@ and @NAME_reset@ instead of NAME_forward; the
-- image arrives row by row, and each layer keeps only the rows it needs (a
-- window of K rows per convolution, one row per pooling, the partial sums of
-- the first dense layer), for microcontrollers with little RAM.
module Gen.C (renderC, cNameProblem, cTooLarge, cFootprint, streamProblem, opsFile) where

import Data.Bits (xor)
import Data.Char (isAscii, isAsciiLower, isDigit, isPrint, ord, toUpper)
import Data.List (intercalate, isInfixOf)
import Data.Word (Word32)
import Language.Haskell.TH.Syntax (addDependentFile, lift, makeRelativeToProject, runIO)
import Numeric (showHex)
import qualified Data.Vector.Unboxed as U

import Gen.Quant (Fmt (..), QConv (..), QLayer (..), QOp (..), actTable, convOutH, convOutW, fmtName, netHashOps, qOpIn, qOpOut)
import Onnx.Chain (Act (..), actName)

-- | The hand-written operators, written next to NAME.c.
opsFile :: FilePath
opsFile = "fixfold_ops.h"

-- | c/fixfold_ops.h, embedded when fixfold is compiled (a change rebuilds this module).
opsHeader :: String
opsHeader =
  $( do
       f <- makeRelativeToProject "c/fixfold_ops.h"
       addDependentFile f
       s <- runIO (readFile f)
       length s `seq` lift s
   )

-- | Why a name does not work as the file name and the prefix of the C
-- identifiers, if it does not:
--
-- * a lower-case letter, then letters, digits and @_@ (a leading underscore
--   gives identifiers C reserves, such as @__forward@);
-- * no @__@ and no trailing @_@ (@a_@ gives @a__forward@: C++ reserves every
--   identifier with @__@, and NAME.h is meant for C++ too);
-- * not the name of a header of the C library or of glibc / POSIX that the
--   C library includes itself (NAME.h would hide it once its directory is on
--   the include path: @stdint@ hides it from NAME.h itself, @features@ breaks
--   glibc's stdint.h), nor 'opsFile', nor @fixfold@ (the operators' prefix);
-- * not a Windows device name (@con.h@, @nul.c@ cannot be created there).
cNameProblem :: String -> Maybe String
cNameProblem s
  | not (startsLower && all (\x -> isAsciiLower x || isDigit x || x == '_') s) =
      Just "must start with a-z, then a-z, 0-9 or _"
  | "__" `isInfixOf` s || last s == '_' = Just "no __ and no trailing _ (C++ reserves identifiers with __)"
  | s `elem` cHeaders = Just "would hide the C library's header of that name"
  | s == "fixfold_ops" = Just ("would overwrite " ++ opsFile)
  | s == "fixfold" = Just "the prefix of the operators in fixfold_ops.h (fixfold_*, FIXFOLD_*)"
  | s `elem` windowsDevices = Just "a Windows device name (no such file can be created there)"
  | otherwise = Nothing
  where
    startsLower = case s of c : _ -> isAsciiLower c; [] -> False
    windowsDevices = words "con prn aux nul" ++ [d ++ show i | d <- ["com", "lpt"], i <- [1 .. 9 :: Int]]

-- | Why the C operators cannot take a network, if they cannot: they index
-- with @int@, so every buffer and weight array must have fewer than 2^31
-- elements (the padded input of a convolution included).
cTooLarge :: [QOp] -> Maybe String
cTooLarge ops = case [(k, what, n) | (k, op) <- zip [0 :: Int ..] ops, (what, n) <- sizes op, n > limit] of
  (k, what, n) : _ ->
    Just ("operator " ++ show k ++ " (" ++ describe (ops !! k) ++ "): its " ++ what ++ " has " ++ show n
          ++ " elements; the C operators index with int (at most " ++ show limit ++ ")")
  [] -> Nothing
  where
    limit = 2 ^ (31 :: Int) - 1 :: Integer
    sizes op = case op of
      QDense l -> [("input", count [qIn l]), ("output", count [qOut l]), ("weight array", count [qIn l, qOut l])]
      QConvOp cv ->
        [ ("input", count [qcC cv, qcH cv, qcW cv])
        , ("padded input", count [qcC cv, qcH cv + 2 * qcP cv, qcW cv + 2 * qcP cv])
        , ("output", count [qcO cv, convOutH cv, convOutW cv])
        , ("weight array", count [qcO cv, qcC cv `div` qcG cv, qcK cv, qcK cv])
        ]
      QPool c h w _ -> [("input", count [c, h, w])]
    count = product . map toInteger

-- | The headers of the C standard library (C23), and of glibc and POSIX that
-- the C library or common programs include themselves, without @.h@.
cHeaders :: [String]
cHeaders =
  words
    "assert complex ctype errno fenv float inttypes iso646 limits locale math setjmp signal stdalign \
    \stdarg stdatomic stdbit stdbool stdckdint stddef stdint stdio stdlib stdnoreturn string tgmath \
    \threads time uchar wchar wctype \
    \features alloca endian strings memory malloc unistd fcntl pthread sched getopt \
    \libgen poll termios dirent dlfcn syslog semaphore spawn search regex glob fnmatch grp pwd \
    \utime wordexp aio monetary netdb nl_types tar cpio iconv langinfo mqueue ndbm ftw"

-- | The licence line of every generated file (LICENSE-EXCEPTION): the output is the user's.
outputNotice :: String
outputNotice = "Output of fixfold: use it under terms of your choice (fixfold Output Exception)."

-- | fixfold_ops.h as written next to NAME.c: 'opsHeader' plus its hash, which NAME.c checks.
opsWritten :: String
opsWritten = case breakOn "#endif /* FIXFOLD_OPS_H */" opsHeader of
  (before, rest@(_ : _)) ->
    before
      ++ "/* set by fixfold when it writes this file (FNV-1a of the file above); every generated\n"
      ++ " * NAME.c checks it, so it builds only with the operators it was generated for */\n"
      ++ "#define FIXFOLD_OPS_HASH " ++ opsHashC ++ "\n\n"
      ++ rest
  _ -> error "c/fixfold_ops.h: no \"#endif /* FIXFOLD_OPS_H */\" line"
  where
    breakOn pat str = go "" str
      where
        go acc t@(c : cs)
          | take (length pat) t == pat = (reverse acc, t)
          | otherwise = go (c : acc) cs
        go acc [] = (reverse acc, [])

-- | FNV-1a (32 bit) of 'opsHeader', as a C literal.
opsHashC :: String
opsHashC = "0x" ++ showHex (foldl' step 2166136261 opsHeader :: Word32) "u"
  where
    step h ch = (h `xor` fromIntegral (ord ch)) * 16777619

-- | Bytes of a value of the format in the C target: 1 (int8_t) if B <= 8, else 2 (int16_t).
valueBytes :: Fmt -> Int
valueBytes (Fmt bits _) = if bits <= 8 then 1 else 2

-- | The C type of a value of the format.
valueType :: Fmt -> String
valueType fmt = if valueBytes fmt == 1 then "int8_t" else "int16_t"

-- | Index of the last operator with multipliers (-1: none); it and everything after it
-- produce 16-bit outputs.
lastMacOf :: [QOp] -> Int
lastMacOf ops = last ((-1) : [k | (k, op) <- zip [0 ..] ops, case op of QPool {} -> False; _ -> True])

-- | Bytes per output value of operator k.
outBytes :: Fmt -> [QOp] -> Int -> Int
outBytes fmt ops k = if k >= lastMacOf ops then 2 else valueBytes fmt

-- | The two buffers of NAME_forward (operator k writes buffer k mod 2, the last one writes
-- out): per buffer its C type and its number of elements.
buffers :: Fmt -> [QOp] -> [(String, Int)]
buffers fmt ops = [buf a | a <- [0, 1], any ((== a) . (`mod` 2) . fst) inner]
  where
    inner = [(k, op) | (k, op) <- zip [0 ..] ops, k < length ops - 1]
    buf a =
      let mine = [(qOpOut op, outBytes fmt ops k) | (k, op) <- inner, k `mod` 2 == a]
          bytes = maximum [n * b | (n, b) <- mine]
       in if any ((== 2) . snd) mine || valueBytes fmt == 2
            then ("int16_t", (bytes + 1) `div` 2)
            else ("int8_t", bytes)

-- | Whether the sums of an operator with multipliers fit int32: per output
-- |bias << frac| + sum |w| * 2^(B-1) < 2^31 (the inputs are B-bit values, at least -2^(B-1)).
-- Then fixfold_dense / fixfold_conv2d accumulate in int32, else in int64; both are exact.
acc32 :: Fmt -> QOp -> Bool
acc32 (Fmt bits frac) op = case op of
  QDense l -> fits (qOut l) (qW l) (qB l)
  QConvOp cv -> fits (qcO cv) (qcW_ cv) (qcB cv)
  QPool {} -> False
  where
    fits o wt b =
      let n = U.length wt `div` max 1 o
          bound k = abs (toInteger (b U.! k)) * 2 ^ frac
                      + sum [abs (toInteger (wt U.! (k * n + i))) | i <- [0 .. n - 1]] * 2 ^ (bits - 1)
       in all (\k -> bound k < 2 ^ (31 :: Int)) [0 .. o - 1]

-- | The scratch of fixfold_conv2d: the zero-padded input of the largest padded layer (values of
-- the format) and the accumulators of one output row (int32_t for the layers that fit 'acc32',
-- int64_t for the others).
scratch :: Fmt -> [QOp] -> (Int, Int, Int)
scratch fmt ops =
  ( maximum (0 : [qcC cv * (qcH cv + 2 * qcP cv) * (qcW cv + 2 * qcP cv) | cv <- convs, qcP cv > 0])
  , maximum (0 : [convOutW cv | cv <- convs, acc32 fmt (QConvOp cv)])
  , maximum (0 : [convOutW cv | cv <- convs, not (acc32 fmt (QConvOp cv))]) )
  where
    convs = [cv | QConvOp cv <- ops]

-- | Why a network cannot be streamed (@fixfold c --stream@), if it cannot: it
-- must start with a convolution or pooling (an image, fed row by row) and end
-- in dense layers, the first of which takes the rows of the last image layer.
streamProblem :: [QOp] -> Maybe String
streamProblem ops = case ops of
  [] -> Just "--stream: the network has no operators"
  QDense _ : _ -> Just "--stream needs a convolution or pooling first (the input of a dense network has no rows)"
  _ | null (dropWhile (not . isDense) ops) -> Just "--stream needs a dense layer after the convolutions"
    | otherwise -> Nothing
  where
    isDense op = case op of QDense _ -> True; _ -> False

-- | The image shape [C][H][W] of the input of operator k of a streamed network (a dense layer:
-- the output of the operator before it), and of its output (convolutions and pooling).
streamIn, streamOut :: [QOp] -> Int -> (Int, Int, Int)
streamIn ops k = case ops !! k of
  QConvOp cv -> (qcC cv, qcH cv, qcW cv)
  QPool c h w _ -> (c, h, w)
  QDense _ -> streamOut ops (k - 1)
streamOut ops k = case ops !! k of
  QConvOp cv -> (qcO cv, convOutH cv, convOutW cv)
  QPool c h w kk -> (c, h `div` kk, w `div` kk)
  QDense l -> (qOut l, 1, 1)

-- | The static arrays of a streamed network (C type, elements, what): per convolution its window
-- of K rows, the shared output row of the convolutions, per pooling one output row, the partial
-- sums of the first dense layer, the buffers of the dense layers after it, the outputs (the last
-- input rows may only feed rows that pooling drops: the outputs can be ready before them).
streamArrays :: Fmt -> [QOp] -> [(String, Int, String)]
streamArrays fmt ops =
  [ (vt, c * kk * (w + 2 * p), "window " ++ show k) | (k, QConvOp (QConv c _ w _ kk p _ _ _ _)) <- rowOps ]
    ++ [ (rowT, rowN, "convrow") | rowBytes > 0 ]
    ++ [ (bytesType (outBytes fmt ops k), c * (w `div` kk), "pool " ++ show k) | (k, QPool c _ w kk) <- rowOps ]
    ++ [ (if acc32 fmt (ops !! sd) then "int32_t" else "int64_t", qOpOut (ops !! sd), "sums") ]
    ++ [ (vt, n, "tail " ++ show a) | (a, n) <- tailBufs ]
    ++ [ ("int16_t", qOpOut (last ops), "result") ]
  where
    vt = valueType fmt
    sd = length (takeWhile (\op -> case op of QDense _ -> False; _ -> True) ops)
    rowOps = take sd (zip [0 ..] ops)
    bytesType b = if b == 1 then "int8_t" else "int16_t"
    rowBytes = maximum (0 : [o * convOutW cv * outBytes fmt ops k | (k, QConvOp cv@(QConv {qcO = o})) <- rowOps])
    (rowT, rowN)
      | or [outBytes fmt ops k == 2 | (k, QConvOp _) <- rowOps] || valueBytes fmt == 2 = ("int16_t", (rowBytes + 1) `div` 2)
      | otherwise = (vt, rowBytes)
    -- the dense layers after the first: operator j (sd <= j < last) writes tail buffer (j - sd) mod 2
    tailBufs =
      [ (a, maximum ns)
      | a <- [0, 1 :: Int]
      , let ns = [qOpOut (ops !! j) | j <- [sd .. length ops - 2], (j - sd) `mod` 2 == a]
      , not (null ns) ]

-- | What a network takes on the target, in bytes: (constants: weights, biases, tables;
-- static buffers and scratch of NAME_forward, or of NAME_row when streamed; the caller's input
-- (one row when streamed) and output arrays).
cFootprint :: Bool -> Fmt -> [QOp] -> (Int, Int, Int)
cFootprint True fmt ops = (consts, statics, io)
  where
    (consts, _, _) = cFootprint False fmt ops
    (_, acc32N, acc64N) = scratch fmt ops
    statics = sum [n * typeBytes t | (t, n, _) <- streamArrays fmt ops] + acc32N * 4 + acc64N * 8
    io = let (c, _, w) = streamIn ops 0 in c * w * valueBytes fmt + qOpOut (last ops) * 2
    typeBytes t = case t of "int8_t" -> 1; "int16_t" -> 2; "int32_t" -> 4; _ -> 8
cFootprint False fmt ops = (consts, statics, io)
  where
    vb = valueBytes fmt
    consts =
      sum [qOut l * (qIn l * vb + 8) | QDense l <- ops]
        + sum [qcO cv * ((qcC cv `div` qcG cv) * qcK cv * qcK cv * vb + 8) | QConvOp cv <- ops]
        + sum [1024 * vb | a <- [Sigmoid, Tanh], a `elem` concatMap opActs ops]
    (padN, acc32N, acc64N) = scratch fmt ops
    statics = sum [n * (if t == "int8_t" then 1 else 2) | (t, n) <- buffers fmt ops] + padN * vb + acc32N * 4 + acc64N * 8
    io = case ops of
      o : _ -> qOpIn o * vb + qOpOut (last ops) * 2
      [] -> 0

-- | The activations of an operator.
opActs :: QOp -> [Act]
opActs (QDense l) = [qAct l]
opActs (QConvOp c) = [qcAct c]
opActs _ = []

-- | NAME.h, NAME.c and 'opsFile' for a network (@source@: the model's file
-- name, for the comments). Values of the format's B bits, stored in int8_t
-- (B <= 8) or int16_t; the last operator with multipliers saturates to 16 bits
-- ('Gen.Quant.forwardNet'), its outputs and all after it are int16_t.
--
-- @stream@ (the network passes 'streamProblem'): NAME_row instead of
-- NAME_forward, the image fed row by row, with a few rows per layer in RAM.
renderC :: Bool -> String -> String -> Fmt -> [QOp] -> [(FilePath, String)]
renderC stream name sourceName fmt@(Fmt bits frac) ops = [(name ++ ".h", header), (name ++ ".c", body), (opsFile, opsWritten)]
  where
    -- ASCII only in the comments: the files are written in the locale's encoding
    source = map (\c -> if isAscii c && isPrint c then c else '?') sourceName
    up = map toUpper name
    hash = "0x" ++ showHex (netHashOps fmt ops) ""
    nIn = case ops of o : _ -> qOpIn o; [] -> 0
    nOut = case reverse ops of o : _ -> qOpOut o; [] -> 0
    macs = sum (map opMacs ops)
    qfmt = fmtName fmt
    -- the outputs: 16 bits, for every B
    outFmt = if bits == 16 then qfmt else fmtName (Fmt 16 frac)
    lastMac = lastMacOf ops
    tableActs = [a | a <- [Sigmoid, Tanh], a `elem` concatMap opActs ops]
    numbered = zip [0 :: Int ..] ops
    (padSize, acc32Size, acc64Size) = scratch fmt ops
    vb = valueBytes fmt
    vt = valueType fmt
    valT = name ++ "_value"
    bufs = buffers fmt ops
    -- the largest array (elements, and bytes): weights, a buffer, the padded input, in and out;
    -- int and the object size must reach it (checked in NAME.c)
    arrays =
      [(qOut l * qIn l, vb) | QDense l <- ops] ++ [(qcO cv * (qcC cv `div` qcG cv) * qcK cv * qcK cv, vb) | QConvOp cv <- ops]
        ++ (if stream
              then [(n, tBytes t) | (t, n, _) <- streamArrays fmt ops] ++ [(rowC * rowW, vb), (nOut, 2)]
              else [(n, tBytes t) | (t, n) <- bufs] ++ [(padSize, vb), (nIn, vb), (nOut, 2)])
        ++ [(1024, vb) | not (null tableActs)]
    tBytes t = case t of "int8_t" -> 1; "int16_t" -> 2; "int32_t" -> 4; _ -> 8 :: Int
    -- streamed: the input image [rowC][rowH][rowW]
    (rowC, rowH, rowW) = streamIn ops 0
    maxElems = maximum (map fst arrays)
    maxBytes = maximum [n * b | (n, b) <- arrays]

    header =
      unlines $
        [ "/*"
        , " * " ++ name ++ ".h - generated by fixfold (Gen.C) from " ++ source ++ "; do not edit."
        , " * " ++ outputNotice
        , " *"
        , " * The quantized network, " ++ qfmt ++ ", bit-exact with fixfold's reference model"
        , " * (Gen.Quant.forwardNet)" ++ (if bits == 16 then " and its FPGA core" else "") ++ ", " ++ show macs ++ " MACs per vector:"
        , " *"
        ]
          ++ [" *   " ++ describe op | op <- ops]
          ++ [" *"]
          ++ (if stream
                then [ " * " ++ name ++ "_row: the " ++ dims [rowC, rowH, rowW] ++ " input image, raw " ++ qfmt ++ " values, one row per call"
                     , " * (" ++ show rowH ++ " rows; row y holds channel 0's values of image row y, then channel 1's, ...)"
                     , " * -> " ++ show nOut ++ " raw " ++ outFmt ++ " outputs after the last row. A few rows per layer in RAM;"
                     ]
                else [ " * " ++ name ++ "_forward: " ++ show nIn ++ " raw " ++ qfmt ++ " inputs in ONNX's order (an image"
                     , " * channel-major: all of channel 0, then channel 1, ...) -> " ++ show nOut ++ " raw " ++ outFmt ++ " outputs;"
                     ])
          ++ [ " * the values are " ++ show bits ++ " bit wide, in " ++ vt ++ " (" ++ valT ++ "; inputs must be in that range),"
             | bits /= 16 ]
          ++ [ " * the outputs 16 bit, as the last layer saturates to 16 bits." | bits /= 16 ]
          ++ [ " * In and out must not overlap. It uses static buffers: one network, one call at a time (built"
             , " * with -DFIXFOLD_STATE='static _Thread_local': one call at a time per thread). Build " ++ name ++ ".c as C,"
             , " * with " ++ opsFile ++ " (the operators) in the same directory."
             , " */"
             , "#ifndef " ++ up ++ "_H"
             , "#define " ++ up ++ "_H"
             , ""
             , "#include <stdint.h>"
             , ""
             , "#ifdef __cplusplus"
             , "extern \"C\" {"
             , "#endif"
             , ""
             , "#define " ++ up ++ "_INPUTS " ++ show nIn
             , "#define " ++ up ++ "_OUTPUTS " ++ show nOut
             , "#define " ++ up ++ "_FRAC " ++ show frac
             , "#define " ++ up ++ "_BITS " ++ show bits ++ " /* value width; the outputs are 16 bit */"
             , "#define " ++ up ++ "_HASH " ++ hash ++ "u /* fixfold's network hash, as in golden.txt */"
             , ""
             , "/* The type of an input value (" ++ show bits ++ " bits). */"
             , "typedef " ++ vt ++ " " ++ valT ++ ";"
             , ""
             ]
          ++ (if stream then streamApi else ["void " ++ name ++ "_forward(const " ++ valT ++ " *in, int16_t *out);"])
          ++ [ ""
             , "/* Index of the first maximal output (as the core's ARGMAX register). */"
             , "int " ++ name ++ "_argmax(const int16_t *out);"
             , ""
             , "#ifdef __cplusplus"
             , "}"
             , "#endif"
             , ""
             , "#endif /* " ++ up ++ "_H */"
             ]

    body =
      intercalate "\n" $
        [ unlines
            [ "/* " ++ name ++ ".c - generated by fixfold (Gen.C) from " ++ source ++ "; do not edit. See " ++ name ++ ".h;"
            , " * the operators are in " ++ opsFile ++ ". " ++ outputNotice ++ " */"
            , "/* AVR: this file at -O3 even in an -Os build (the Arduino IDE's): about 3.7x faster for the"
            , " * MNIST CNN, about 2 KB more flash (measured in simavr) */"
            , "#if defined(__AVR__)"
            , "#pragma GCC optimize (\"O3\")"
            , "#endif"
            , "#include <limits.h>"
            , "#include \"" ++ name ++ ".h\""
            , "#include \"" ++ opsFile ++ "\""
            , ""
            , "#if !defined(FIXFOLD_OPS_HASH) || FIXFOLD_OPS_HASH != " ++ opsHashC
            , "#error \"" ++ opsFile ++ " is not the one this file was generated with: generate both with the same fixfold\""
            , "#endif"
            , "/* the largest array has " ++ show maxElems ++ " elements; the largest " ++ show maxBytes ++ " bytes */"
            , "#if INT_MAX < " ++ show maxElems
            , "#error \"" ++ name ++ ": an array of " ++ show maxElems ++ " elements, more than int indexes on this compiler (a 16-bit int: at most 32767)\""
            , "#endif"
            , "#if PTRDIFF_MAX < " ++ show maxBytes
            , "#error \"" ++ name ++ ": an array of " ++ show maxBytes ++ " bytes, more than this compiler's largest object (AVR: 32767)\""
            , "#endif"
            ]
        ]
          ++ [tableCode | not (null tableActs)]
          ++ concatMap (uncurry constants) numbered
          ++ [accScratch]
          ++ [if stream then streamCode else forwardCode]
          ++ [argmaxCode]

    -- Sigmoid / Tanh: Gen.Quant.actTable (indexed by fixfold_tindex, Gen.Quant.actIndex)
    tableCode =
      unlines $
        concat
          [ ["static const FIXFOLD_FLASH " ++ vt ++ " " ++ tableName a ++ "[" ++ show (U.length t) ++ "] = {"] ++ wrap 4 (U.toList t) ++ ["};"]
          | a <- tableActs
          , Just t <- [actTable fmt a]
          ]
    tableName a = name ++ "_" ++ actName a

    -- fixfold_act's arguments: the activation, LeakyReLU's shift, the table
    actArgs a = case a of
      Linear -> "FIXFOLD_LINEAR, 0, 0"
      ReLU -> "FIXFOLD_RELU, 0, 0"
      LeakyReLU k -> "FIXFOLD_LEAKY, " ++ show k ++ ", 0"
      _ -> "FIXFOLD_TABLE, 0, " ++ tableName a

    wName k = name ++ "_w" ++ show k
    bName k = name ++ "_b" ++ show k
    -- bias << frac, exact in int64. Written with LL: at --frac 16 a bias of -32768 is -2^31, and
    -- the literal 2147483648 has no signed type where long has 32 bits and C90 rules apply (MSVC)
    shifted b = map (* (2 ^ frac)) (U.toList b)

    -- the weights and biases of operator k (none for pooling)
    constants k op = case op of
      QDense (QLayer i o _ wt b) -> [arrayDecls [o, i] wt b]
      QConvOp (QConv c _ _ o kk _ g _ wt b) -> [arrayDecls [o, c `div` g, kk, kk] wt b]
      QPool {} -> []
      where
        arrayDecls wDims wt b =
          unlines $
            ["/* operator " ++ show k ++ ": " ++ describe op ++ " */"]
              ++ ["static const FIXFOLD_FLASH " ++ vt ++ " " ++ wName k ++ concatMap (\x -> "[" ++ show x ++ "]") wDims ++ " = {"]
              ++ initializer 4 wDims (U.toList wt)
              ++ ["};", "static const FIXFOLD_FLASH int64_t " ++ bName k ++ "[" ++ show (U.length b) ++ "] = { /* bias << " ++ show frac ++ " */"]
              ++ wrapWith "LL" 4 (shifted b)
              ++ ["};"]

    -- one fixfold_* call per operator, from x to y
    call k op x y = case op of
      QDense (QLayer i o a _ _) ->
        "fixfold_dense(" ++ args [x, show vb, y, show ob, "&" ++ wName k ++ "[0][0]", bName k, show i, show o, fracM, bitsArg, actArgs a, a32] ++ ");"
      QConvOp (QConv c h w o kk p g a _ _) ->
        "fixfold_conv2d(" ++ args [x, show vb, y, show ob, "&" ++ wName k ++ "[0][0][0][0]", bName k, show c, show h, show w, show o, show kk, show p, show g, fracM, bitsArg, actArgs a, if p > 0 then padName else "0", a32, if acc32 fmt op then acc32Name else "0", if acc32 fmt op then "0" else acc64Name] ++ ");"
      QPool c h w kk -> "fixfold_maxpool(" ++ args [x, show (if k == 0 then vb else outBytes fmt ops (k - 1)), y, show ob, show c, show h, show w, show kk] ++ ");"
      where
        args = intercalate ", "
        ob = outBytes fmt ops k
        a32 = if acc32 fmt op then "1" else "0"
        bitsArg = if k == lastMac then "16" else up ++ "_BITS"
    fracM = up ++ "_FRAC"
    padName = name ++ "_pad"
    bufName a = name ++ "_buf" ++ show a
    acc32Name = name ++ "_acc32"
    acc64Name = name ++ "_acc64"

    -- fixfold_conv2d's row of sums (unused with FIXFOLD_CONV_DIRECT)
    accScratch =
      unlines $
        ["/* scratch of fixfold_conv2d: the accumulators of one output row (int32_t where the sums fit) */" | acc32Size + acc64Size > 0]
          ++ ["#if FIXFOLD_CONV_DIRECT /* (unused) */" | acc32Size + acc64Size > 0]
          ++ ["#define " ++ acc32Name ++ " 0" | acc32Size > 0]
          ++ ["#define " ++ acc64Name ++ " 0" | acc64Size > 0]
          ++ ["#else" | acc32Size + acc64Size > 0]
          ++ ["FIXFOLD_STATE int32_t " ++ acc32Name ++ "[" ++ show acc32Size ++ "];" | acc32Size > 0]
          ++ ["FIXFOLD_STATE int64_t " ++ acc64Name ++ "[" ++ show acc64Size ++ "];" | acc64Size > 0]
          ++ ["#endif" | acc32Size + acc64Size > 0]

    forwardCode =
      unlines $
        [ "/* scratch of fixfold_conv2d: the zero-padded input of the largest padded layer */"
        | padSize > 0
        ]
          ++ ["FIXFOLD_STATE " ++ vt ++ " " ++ padName ++ "[" ++ show padSize ++ "];" | padSize > 0]
          ++ ["/* intermediate values: operator k writes buffer k % 2 */" | not (null bufs)]
          ++ ["FIXFOLD_STATE " ++ t ++ " " ++ bufName a ++ "[" ++ show n ++ "];" | (a, (t, n)) <- zip [0 :: Int ..] bufs]
          ++ ["" | not (null bufs)]
          ++ [ "void " ++ name ++ "_forward(const " ++ valT ++ " *in, int16_t *out)"
             , "{"
             ]
          ++ concat
            [ ["    /* " ++ show k ++ ": " ++ describe op ++ " */", "    " ++ call k op (src k) (dst k)]
            | (k, op) <- numbered
            ]
          ++ [ "}" ]
      where
        lastK = length ops - 1
        src k = if k == 0 then "in" else bufName ((k - 1) `mod` 2)
        dst k = if k == lastK then "out" else bufName (k `mod` 2)

    argmaxCode =
      unlines
             [ "int " ++ name ++ "_argmax(const int16_t *out)"
             , "{"
             , "    int k = 0;"
             , "    for (int o = 1; o < " ++ show nOut ++ "; o++)"
             , "        if (out[o] > out[k]) k = o;"
             , "    return k;"
             , "}"
             ]

    -- NAME.h's declarations of a streamed network
    streamApi =
      [ "#define " ++ up ++ "_ROWS " ++ show rowH ++ " /* rows of the input image */"
      , "#define " ++ up ++ "_COLS " ++ show rowW
      , "#define " ++ up ++ "_CHANNELS " ++ show rowC
      , ""
      , "/* One row of the input image: " ++ up ++ "_CHANNELS * " ++ up ++ "_COLS values, channel 0's first. Returns 1"
      , " * after the image's last row, with the outputs in out; else 0 (out untouched). The next"
      , " * call starts the next image. */"
      , "int " ++ name ++ "_row(const " ++ valT ++ " *row, int16_t *out);"
      , ""
      , "/* Forget a partly fed image (not needed between whole images). */"
      , "void " ++ name ++ "_reset(void);"
      ]

    -- NAME_row: per operator a stage that takes one row ([C][W]) and passes its output rows on;
    -- the first dense layer sums row by row, the dense layers after it run on whole vectors
    streamCode =
      unlines $
        ["/* streaming state: a few rows per layer */"]
          ++ ["FIXFOLD_STATE " ++ t ++ " " ++ arrName what ++ "[" ++ show n ++ "];" | (t, n, what) <- streamArrays fmt ops]
          ++ ["FIXFOLD_STATE int " ++ rowsName ++ "; /* input rows of this image so far */", ""]
          ++ concatMap stage (reverse [0 .. sd])
          ++ [ "int " ++ name ++ "_row(const " ++ valT ++ " *row, int16_t *out)"
             , "{"
             , "    " ++ sName 0 ++ "(row);"
             , "    if (++" ++ rowsName ++ " < " ++ show rowH ++ ") return 0;"
             , "    " ++ rowsName ++ " = 0; /* the image's last row: the outputs are ready */"
             , "    memcpy(out, " ++ arrName "result" ++ ", sizeof " ++ arrName "result" ++ ");"
             , "    return 1;"
             , "}"
             , ""
             , "void " ++ name ++ "_reset(void)"
             , "{"
             ]
          ++ ["    " ++ c ++ " = 0;" | c <- rowsName : counters]
          ++ ["    memset(" ++ arrName "sums" ++ ", 0, sizeof " ++ arrName "sums" ++ ");", "}"]
      where
        arrName what = name ++ "_" ++ filter (/= ' ') what
        rowsName = name ++ "_rows"
        sName k = name ++ "_s" ++ show (k :: Int)
        pushName k = name ++ "_push" ++ show k
        nName k = name ++ "_n" ++ show k
        pName k = name ++ "_p" ++ show k
        counters = concat [cs | k <- [0 .. sd], let cs = stageCounters k]
        stageCounters k = case ops !! k of
          QConvOp cv -> [pName k] ++ [nName k | qcP cv > 0]
          _ -> [nName k]
        next k = sName (k + 1)
        inB k = if k == 0 then vb else outBytes fmt ops (k - 1)
        stage k = case ops !! k of
          QConvOp cv@(QConv c h w o kk p g a _ _) ->
            let wp = w + 2 * p
                a32 = acc32 fmt (QConvOp cv)
             in [ "/* " ++ show k ++ ": " ++ describe (ops !! k) ++ ": a window of " ++ show kk ++ " rows */"
                , "FIXFOLD_STATE int " ++ pName k ++ ";" ]
                  ++ ["FIXFOLD_STATE int " ++ nName k ++ ";" | p > 0]
                  ++ [ "static void " ++ pushName k ++ "(const void *row)"
                     , "{"
                     , "    fixfold_win_push(" ++ intercalate ", " [arrName ("window " ++ show k), show (inB k), show c, show kk, show w, show p, "row"] ++ ");"
                     , "    if (++" ++ pName k ++ " >= " ++ show kk ++ ") {"
                     , "        fixfold_conv2d(" ++ intercalate ", "
                         [ arrName ("window " ++ show k), show (inB k), arrName "convrow", show (outBytes fmt ops k), "&" ++ wName k ++ "[0][0][0][0]"
                         , bName k, show c, show kk, show wp, show o, show kk, "0", show g, fracM, bitsOf k, actArgs a, "0"
                         , if a32 then "1" else "0", if a32 then acc32Name else "0", if a32 then "0" else acc64Name ] ++ ");"
                     , "        " ++ next k ++ "(" ++ arrName "convrow" ++ ");"
                     , "    }"
                     , "    if (" ++ pName k ++ " == " ++ show (h + 2 * p) ++ ") " ++ pName k ++ " = 0;"
                     , "}"
                     , "static void " ++ sName k ++ "(const void *row)"
                     , "{"
                     ]
                  ++ (if p > 0
                        then [ "    if (" ++ nName k ++ "++ == 0) /* zero rows above the image */"
                             , "        for (int i = 0; i < " ++ show p ++ "; i++) " ++ pushName k ++ "(0);"
                             , "    " ++ pushName k ++ "(row);"
                             , "    if (" ++ nName k ++ " == " ++ show h ++ ") { /* and below */"
                             , "        " ++ nName k ++ " = 0;"
                             , "        for (int i = 0; i < " ++ show p ++ "; i++) " ++ pushName k ++ "(0);"
                             , "    }" ]
                        else ["    " ++ pushName k ++ "(row);"])
                  ++ ["}", ""]
          QPool c h w kk ->
            let pool = arrName ("pool " ++ show k)
             in [ "/* " ++ show k ++ ": " ++ describe (ops !! k) ++ ": one output row */"
                , "FIXFOLD_STATE int " ++ nName k ++ ";"
                , "static void " ++ sName k ++ "(const void *row)"
                , "{"
                , "    const int r = " ++ nName k ++ "++;"
                , "    if (r < " ++ show ((h `div` kk) * kk) ++ ") {"
                , "        fixfold_pool_row(" ++ intercalate ", " ["row", show (inB k), pool, show (outBytes fmt ops k), "r % " ++ show kk ++ " == 0", show c, show w, show kk] ++ ");"
                , "        if (r % " ++ show kk ++ " == " ++ show (kk - 1) ++ ") " ++ next k ++ "(" ++ pool ++ ");"
                , "    }"
                , "    if (" ++ nName k ++ " == " ++ show h ++ ") " ++ nName k ++ " = 0;"
                , "}"
                , "" ]
          QDense (QLayer i o a _ _) ->
            let (c, h, w) = streamIn ops k
                a32 = acc32 fmt (ops !! k)
                sums = arrName "sums"
                accArgs = if a32 then ["1", sums, "0"] else ["0", "0", sums]
                dstK = if k == lastK then arrName "result" else arrName ("tail " ++ show (0 :: Int))
             in [ "/* " ++ show k ++ ": " ++ describe (ops !! k) ++ ": partial sums, row by row */"
                , "FIXFOLD_STATE int " ++ nName k ++ ";"
                , "static void " ++ sName k ++ "(const void *row)"
                , "{"
                , "    fixfold_dense_row(" ++ intercalate ", " ([ "row", show (inB k), "&" ++ wName k ++ "[0][0]", show i, show o, show h, show w, show c, nName k] ++ accArgs) ++ ");"
                , "    if (++" ++ nName k ++ " == " ++ show h ++ ") { /* the image's last row */"
                , "        " ++ nName k ++ " = 0;"
                , "        fixfold_dense_fin(" ++ intercalate ", " ([dstK, show (outBytes fmt ops k), bName k, show o, fracM, bitsOf k, actArgs a, show vb] ++ accArgs) ++ ");"
                ]
                  ++ [ "        " ++ call j (ops !! j) (tailSrc j) (tailDst j) | j <- [k + 1 .. lastK] ]
                  ++ [ "    }"
                     , "}"
                     , "" ]
        lastK = length ops - 1
        tailSrc j = arrName ("tail " ++ show ((j - 1 - sd) `mod` 2))
        tailDst j = if j == lastK then arrName "result" else arrName ("tail " ++ show ((j - sd) `mod` 2))
        bitsOf k = if k == lastMac then "16" else up ++ "_BITS"

    -- the first dense layer of a streamed network
    sd = length (takeWhile (\op -> case op of QDense _ -> False; _ -> True) ops)

-- | One line per operator, for the comments.
describe :: QOp -> String
describe (QDense l) = "dense " ++ show (qIn l) ++ " -> " ++ show (qOut l) ++ ", " ++ actName (qAct l)
describe (QConvOp cv) =
  "conv " ++ show (qcK cv) ++ "x" ++ show (qcK cv) ++ (if qcP cv > 0 then " pad " ++ show (qcP cv) else "")
    ++ (if qcG cv > 1 then " group " ++ show (qcG cv) else "")
    ++ ", " ++ dims [qcC cv, qcH cv, qcW cv] ++ " -> " ++ dims [qcO cv, convOutH cv, convOutW cv] ++ ", " ++ actName (qcAct cv)
describe (QPool c h w k) = "maxpool " ++ show k ++ "x" ++ show k ++ ", " ++ dims [c, h, w] ++ " -> " ++ dims [c, h `div` k, w `div` k]

dims :: [Int] -> String
dims = intercalate "x" . map show

opMacs :: QOp -> Int
opMacs (QDense l) = qIn l * qOut l
opMacs (QConvOp cv) = qcO cv * (qcC cv `div` qcG cv) * length (inside convOutH qcH) * length (inside convOutW qcW)
  where
    -- (output row, kernel row) pairs inside the image (columns alike): padding costs no MACs
    inside out size = [() | o <- [0 .. out cv - 1], i <- [0 .. qcK cv - 1], let y = o + i - qcP cv, y >= 0, y < size cv]
opMacs QPool {} = 0

-- | A nested C initializer for an array of the given dimensions: a sub-array
-- of up to 16 values on one line, longer 1-D runs wrapped at 16 values.
initializer :: Int -> [Int] -> [Int] -> [String]
initializer ind ds vs = case ds of
  [_] -> wrap ind vs
  _ : inner ->
    let n = product inner
     in [ if n <= 16 then pad ++ inline inner chunk ++ "," else intercalate "\n" ([pad ++ "{"] ++ initializer (ind + 4) inner chunk ++ [pad ++ "},"])
        | chunk <- chunks n vs
        ]
  [] -> []
  where
    pad = replicate ind ' '
    inline [_] xs = "{" ++ intercalate ", " (map show xs) ++ "}"
    inline (_ : inner) xs = "{" ++ intercalate ", " [inline inner c | c <- chunks (product inner) xs] ++ "}"
    inline [] _ = ""

-- | Values, comma-separated, 16 per line.
wrap :: Int -> [Int] -> [String]
wrap = wrapWith ""

-- | 'wrap' with a suffix on every value ("LL").
wrapWith :: String -> Int -> [Int] -> [String]
wrapWith sfx ind vs = [replicate ind ' ' ++ intercalate ", " (map ((++ sfx) . show) c) ++ "," | c <- chunks 16 vs]

chunks :: Int -> [a] -> [[a]]
chunks n xs
  | n <= 0 || null xs = []
  | otherwise = let (a, b) = splitAt n xs in a : chunks n b
