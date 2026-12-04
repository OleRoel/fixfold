-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE TemplateHaskell #-}

-- | A C version of the quantized network, for processors (a Raspberry Pi, a
-- PC, a microcontroller with a 32-bit @int@: the operators refuse a 16-bit
-- one): the second compile target next to 'Gen.Clash',
-- from the same 'QOp's, bit-exact with 'Gen.Quant.forwardNet' and so with
-- the FPGA core. Three files (C11, no dependencies but the C library):
--
-- > NAME.h               NAME_INPUTS, NAME_OUTPUTS, NAME_FRAC, NAME_BITS, NAME_HASH, and
-- >                      void NAME_forward (const int16_t *in, int16_t *out);  raw Q values, ONNX order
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
module Gen.C (renderC, cNameProblem, cTooLarge, opsFile) where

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
        , ("weight array", count [qcO cv, qcC cv, qcK cv, qcK cv])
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

-- | NAME.h, NAME.c and 'opsFile' for a network (@source@: the model's file
-- name, for the comments). Values of the format's B bits, stored in int16_t;
-- the last operator with multipliers saturates to 16 bits ('Gen.Quant.forwardNet').
renderC :: String -> String -> Fmt -> [QOp] -> [(FilePath, String)]
renderC name sourceName fmt@(Fmt bits frac) ops = [(name ++ ".h", header), (name ++ ".c", body), (opsFile, opsWritten)]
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
    lastMac = last ((-1) : [k | (k, op) <- numbered, case op of QPool {} -> False; _ -> True])
    tableActs = [a | a <- [Sigmoid, Tanh], a `elem` concatMap opActs ops]
    opActs (QDense l) = [qAct l]
    opActs (QConvOp c) = [qcAct c]
    opActs _ = []
    bufSize = maximum (1 : map qOpOut (drop 1 (reverse ops)))
    numbered = zip [0 :: Int ..] ops
    convs = [cv | QConvOp cv <- ops]
    -- fixfold_conv2d's scratch: the zero-padded input of the largest padded layer, one output row
    padSize = maximum (0 : [qcC cv * (qcH cv + 2 * qcP cv) * (qcW cv + 2 * qcP cv) | cv <- convs, qcP cv > 0])
    accSize = maximum (0 : map convOutW convs)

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
          ++ [ " *"
             , " * " ++ name ++ "_forward: " ++ show nIn ++ " raw " ++ qfmt ++ " inputs in ONNX's order (an image"
             , " * channel-major: all of channel 0, then channel 1, ...) -> " ++ show nOut ++ " raw " ++ outFmt ++ " outputs;"
             ]
          ++ [ " * the values are " ++ show bits ++ " bit wide, in int16_t (inputs must be in that range), the outputs"
             | bits /= 16 ]
          ++ [ " * 16 bit, as the last layer saturates to 16 bits." | bits /= 16 ]
          ++ [ " * In and out must not overlap. It uses static buffers: one call at a time. Build " ++ name ++ ".c as C,"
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
             , "void " ++ name ++ "_forward(const int16_t *in, int16_t *out);"
             , ""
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
            , "#include \"" ++ name ++ ".h\""
            , "#include \"" ++ opsFile ++ "\""
            , ""
            , "#if !defined(FIXFOLD_OPS_HASH) || FIXFOLD_OPS_HASH != " ++ opsHashC
            , "#error \"" ++ opsFile ++ " is not the one this file was generated with: generate both with the same fixfold\""
            , "#endif"
            ]
        ]
          ++ [tableCode | not (null tableActs)]
          ++ concatMap (uncurry constants) numbered
          ++ [forwardCode]

    -- Sigmoid / Tanh: Gen.Quant.actTable (indexed by fixfold_tindex, Gen.Quant.actIndex)
    tableCode =
      unlines $
        concat
          [ ["static const int16_t " ++ tableName a ++ "[" ++ show (U.length t) ++ "] = {"] ++ wrap 4 (U.toList t) ++ ["};"]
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
      QDense (QLayer i o _ wt b) -> [arrays [o, i] wt b]
      QConvOp (QConv c _ _ o kk _ _ wt b) -> [arrays [o, c, kk, kk] wt b]
      QPool {} -> []
      where
        arrays wDims wt b =
          unlines $
            ["/* operator " ++ show k ++ ": " ++ describe op ++ " */"]
              ++ ["static const int16_t " ++ wName k ++ concatMap (\x -> "[" ++ show x ++ "]") wDims ++ " = {"]
              ++ initializer 4 wDims (U.toList wt)
              ++ ["};", "static const int64_t " ++ bName k ++ "[" ++ show (U.length b) ++ "] = { /* bias << " ++ show frac ++ " */"]
              ++ wrapWith "LL" 4 (shifted b)
              ++ ["};"]

    -- one fixfold_* call per operator, from x to y
    call k op x y = case op of
      QDense (QLayer i o a _ _) ->
        "fixfold_dense(" ++ args [x, y, "&" ++ wName k ++ "[0][0]", bName k, show i, show o, fracM, bitsArg, actArgs a] ++ ");"
      QConvOp (QConv c h w o kk p a _ _) ->
        "fixfold_conv2d(" ++ args [x, y, "&" ++ wName k ++ "[0][0][0][0]", bName k, show c, show h, show w, show o, show kk, show p, fracM, bitsArg, actArgs a, if p > 0 then padName else "0", accName] ++ ");"
      QPool c h w kk -> "fixfold_maxpool(" ++ args [x, y, show c, show h, show w, show kk] ++ ");"
      where
        args = intercalate ", "
        bitsArg = if k == lastMac then "16" else up ++ "_BITS"
    fracM = up ++ "_FRAC"
    padName = name ++ "_pad"
    accName = name ++ "_acc"

    forwardCode =
      unlines $
        [ "/* scratch of fixfold_conv2d: the zero-padded input of the largest padded layer */"
        | padSize > 0
        ]
          ++ ["static int16_t " ++ padName ++ "[" ++ show padSize ++ "];" | padSize > 0]
          ++ ["/* scratch of fixfold_conv2d: the accumulators of one output row */" | accSize > 0]
          ++ ["static int64_t " ++ accName ++ "[" ++ show accSize ++ "];" | accSize > 0]
          ++ ["" | accSize > 0]
          ++ [ "void " ++ name ++ "_forward(const int16_t *in, int16_t *out)"
             , "{"
             ]
          ++ ["    static int16_t buf[2][" ++ show bufSize ++ "];" | length ops > 1]
          ++ concat
            [ ["    /* " ++ show k ++ ": " ++ describe op ++ " */", "    " ++ call k op (src k) (dst k)]
            | (k, op) <- numbered
            ]
          ++ [ "}"
             , ""
             , "int " ++ name ++ "_argmax(const int16_t *out)"
             , "{"
             , "    int k = 0;"
             , "    for (int o = 1; o < " ++ show nOut ++ "; o++)"
             , "        if (out[o] > out[k]) k = o;"
             , "    return k;"
             , "}"
             ]
      where
        lastK = length ops - 1
        src k = if k == 0 then "in" else "buf[" ++ show ((k - 1) `mod` 2) ++ "]"
        dst k = if k == lastK then "out" else "buf[" ++ show (k `mod` 2) ++ "]"

-- | One line per operator, for the comments.
describe :: QOp -> String
describe (QDense l) = "dense " ++ show (qIn l) ++ " -> " ++ show (qOut l) ++ ", " ++ actName (qAct l)
describe (QConvOp cv) =
  "conv " ++ show (qcK cv) ++ "x" ++ show (qcK cv) ++ (if qcP cv > 0 then " pad " ++ show (qcP cv) else "")
    ++ ", " ++ dims [qcC cv, qcH cv, qcW cv] ++ " -> " ++ dims [qcO cv, convOutH cv, convOutW cv] ++ ", " ++ actName (qcAct cv)
describe (QPool c h w k) = "maxpool " ++ show k ++ "x" ++ show k ++ ", " ++ dims [c, h, w] ++ " -> " ++ dims [c, h `div` k, w `div` k]

dims :: [Int] -> String
dims = intercalate "x" . map show

opMacs :: QOp -> Int
opMacs (QDense l) = qIn l * qOut l
opMacs (QConvOp cv) = qcO cv * qcC cv * length (inside convOutH qcH) * length (inside convOutW qcW)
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
