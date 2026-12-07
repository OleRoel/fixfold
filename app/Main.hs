-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | fixfold
--
-- > fixfold inspect MODEL.onnx      print the decoded graph
-- > fixfold check MODEL.onnx GOLDEN.txt [--frac F] [--bits B]
-- >                                    the quantized network (Gen.Quant.forwardNet, no Clash)
-- >                                    against a golden file (MLPs and CNNs; docs/formats.md)
-- > fixfold golden MODEL.onnx INPUTS.txt [--frac F] [--bits B] [--out FILE]
-- >                                    a golden file of the reference model on the
-- >                                    input vectors of another golden file
-- > fixfold generate MODEL.onnx [--out DIR] [--frac F] [--in-beat N] [--pe P1,P2,..] [--simd S1,S2,..] [--name MODULE] [--top net|nncore] [--cycles L,T[,C]]
-- >                                    write the Clash top level and ROM files (Gen.Clash);
-- >                                    for a CNN, measure its cycle counts in simulation
-- >                                    (make measure, in a checkout of the repository)
-- >                                    unless --cycles gives them
-- > fixfold c MODEL.onnx [--out DIR] [--frac F] [--bits B] [--name NAME]
-- >                                    write NAME.c and NAME.h, the network in C for
-- >                                    processors (Gen.C), bit-exact with the reference
module Main (main) where

import Control.Monad (forM_, when)
import Data.Maybe (isNothing)
import System.Process (readProcessWithExitCode)
import System.Exit (ExitCode (..))
import Data.List (intercalate)
import qualified Data.Map.Strict as M
import Numeric (showHex)
import System.Directory (createDirectoryIfMissing)
import System.Environment (getArgs)
import System.Exit (exitFailure)
import System.FilePath (takeFileName, (</>))
import System.IO (hPutStrLn, stderr)
import Text.Read (readMaybe)

import Gen.C (cFootprint, cNameProblem, cTooLarge, renderC, streamProblem)
import Gen.Clash
import Gen.Qnet (renderQnet)
import Gen.Golden (Golden (..), Report (..), checkGolden, parseGolden, renderGolden)
import Gen.Quant (Fmt (..), QConv (..), QLayer (..), QOp (..), fmtName, fmtProblem, inRange, netHashOps, q16, qOpIn, quantizeNet)
import Onnx.Chain (actName, toNet)
import Onnx.Model

usage :: String
usage =
  unlines
    [ "usage: fixfold inspect MODEL.onnx"
    , "       fixfold check MODEL.onnx GOLDEN.txt [--frac F] [--bits B]"
    , "       fixfold golden MODEL.onnx INPUTS.txt [--frac F] [--bits B] [--out FILE]"
    , "       fixfold generate MODEL.onnx [--out DIR] [--frac F] [--in-beat N] [--pe P1,P2,..] [--simd S1,S2,..] [--name MODULE] [--top net|nncore] [--golden FILE] [--qnet] [--cycles L,T[,C]]"
    , "       fixfold c MODEL.onnx [--out DIR] [--frac F] [--bits B] [--name NAME] [--stream]"
    , ""
    , "check, golden, c, generate: --frac 8, --bits 16: values of B bits with F fractional bits, Q(B-F).F; the"
    , "          last layer with multipliers saturates to 16 bits (docs/formats.md, section 1)."
    , "          generate takes them too (not with --qnet)"
    , ""
    , "generate: --out build/gen, --frac 8 (Q8.8), --in-beat 1 (input values per beat; a network that"
    , "          starts with an image: its channels, one pixel per beat),"
    , "          --pe nOut of every layer (neurons computed in parallel),"
    , "          --simd 1 for every layer (inputs per cycle; must divide the layer's input beat width), --name Net,"
    , "          --top net (stream top level only) or nncore (also NNCore.hs: the network behind an"
    , "          Avalon-MM register map, entity nn_core; docs/formats.md, section 5),"
    , "          --golden FILE (with --top nncore: copy a golden file to DIR/golden.txt with the core's"
    , "          cycles and lanes; outputs computed from its inputs unless its hash is the network's),"
    , "          --qnet (also DIR/network.qnet: the quantized network as text, read by SiliconBrain's"
    , "          host tools; src/Gen/Qnet.hs),"
    , "          --cycles L,T[,C] (CNN: latency, cycles per vector and, with --top nncore, the core's"
    , "          CYCLES, instead of measuring them). Measuring runs 'make measure' (and with --top nncore"
    , "          'make measure-avalon') in the current directory: it needs a checkout of the fixfold"
    , "          repository (its Makefile and clash/tests), which the Hackage packages do not include,"
    , "          and --name Net. Installed from Hackage: give the counts with --cycles, measured once"
    , "          in a checkout"
    , ""
    , "c:        the network in C for processors (Gen.C): DIR/NAME.c and DIR/NAME.h, NAME_forward and"
    , "          NAME_argmax; --out build/c, --frac 8, --name net (a-z first, then a-z, 0-9, _);"
    , "          --stream: NAME_row instead of NAME_forward, the image fed row by row, a few rows"
    , "          per layer in RAM (for microcontrollers: convolutions and pooling, then dense layers)"
    ]

main :: IO ()
main = do
  args <- getArgs
  case args of
    ["inspect", path] -> readModel path >>= inspect
    "check" : path : gold : opts -> either die' (check path gold . fst) (goldArgs opts (q16 8, Nothing))
    "golden" : path : inputs : opts -> either die' (golden path inputs) (goldArgs opts (q16 8, Nothing))
    "c" : path : opts -> either die' (genC path) (cArgs opts ("build/c", q16 8, "net", False))
    "generate" : path : opts -> either die' (generate path) (genArgs opts (GenArgs "build/gen" (Opts 8 Nothing Nothing Nothing "Net" TopNet path Nothing Nothing 16) Nothing False))
    _ -> die' usage
  where
    die' msg = hPutStrLn stderr msg >> exitFailure

-- | Output directory, options, golden file to copy (--golden), write network.qnet (--qnet).
data GenArgs = GenArgs FilePath Opts (Maybe FilePath) Bool

genArgs :: [String] -> GenArgs -> Either String GenArgs
genArgs args ga@(GenArgs out o gold qn) = case args of
  [] -> Right ga
  "--out" : d : rest -> genArgs rest (GenArgs d o gold qn)
  "--frac" : v : rest -> num v >>= \f -> next rest o {oFrac = f}
  "--bits" : v : rest -> num v >>= \b -> next rest o {oBits = b}
  "--in-beat" : v : rest -> num v >>= \n -> next rest o {oInBeat = Just n}
  "--pe" : v : rest -> mapM num (splitOn ',' v) >>= \ps -> next rest o {oPe = Just ps}
  "--simd" : v : rest -> mapM num (splitOn ',' v) >>= \ss -> next rest o {oSimd = Just ss}
  "--top" : "net" : rest -> next rest o {oTop = TopNet}
  "--top" : "nncore" : rest -> next rest o {oTop = TopNNCore}
  "--top" : v : _ -> Left ("--top must be net or nncore, not " ++ show v)
  "--name" : v : rest -> next rest o {oModule = v}
  "--golden" : f : rest -> genArgs rest (GenArgs out o (Just f) qn)
  "--qnet" : rest -> genArgs rest (GenArgs out o gold True)
  "--cycles" : v : rest -> case mapM num (splitOn ',' v) of
    Right [l, t] -> next rest o {oCycles = Just (l, t)}
    Right [l, t, c] -> next rest o {oCycles = Just (l, t), oCoreCycles = Just c}
    _ -> Left ("--cycles takes latency,throughput[,core cycles], not " ++ show v)
  a : _ -> Left ("unknown argument " ++ show a ++ "\n\n" ++ usage)
  where
    next rest o' = genArgs rest (GenArgs out o' gold qn)
    num v = maybe (Left ("not a number: " ++ show v)) Right (readMaybe v)
    splitOn c xs = case break (== c) xs of
      (a, []) -> [a]
      (a, _ : rest) -> a : splitOn c rest

generate :: FilePath -> GenArgs -> IO ()
generate path (GenArgs out o0 gold qnet) = do
  m <- readModel path
  goldTxt <- traverse readFile gold
  let result = do
        (ops, notes) <- toNet (mGraph m)
        maybe (Right ()) Left (fmtProblem (optsFmt o0))
        when (qnet && oBits o0 /= 16) $ Left "--qnet: network.qnet holds 16-bit networks only (SiliconBrain's host tools)"
        let q = quantizeNet (optsFmt o0) ops
        sts <- plan o0 q
        when (goldTxt /= Nothing && oTop o0 /= TopNNCore) $ Left "--golden needs --top nncore"
        let nIn = case q of op : _ -> qOpIn op; [] -> 0
        when (oTop o0 == TopNNCore && nIn > 1024) $
          Left ("--top nncore: the network has " ++ show nIn ++ " inputs, the Avalon-MM register map at most 1024 (INPUT[0..1023]; docs/formats.md)")
        when (isCnn sts && isNothing (oCycles o0) && oModule o0 /= "Net") $
          Left "measuring the cycle counts of a CNN needs --name Net (or give them with --cycles L,T[,C])"
        Right (q, sts, notes)
  (q, sts, notes) <- either (\err -> hPutStrLn stderr (path ++ ": " ++ err) >> exitFailure) pure result
  createDirectoryIfMissing True out
  let write o = do
        forM_ (render o q sts) $ \(name, text) -> writeFile (out </> name) text
        -- --qnet: the quantized network as text, for SiliconBrain's host tools (Gen.Qnet)
        when qnet $
          writeFile (out </> "network.qnet") (renderQnet (oFrac o) (maximum (1 : [fPe fd * fS fd | fd <- macFolds sts])) q)
        case goldTxt of
          Nothing -> pure Nothing
          Just t -> case goldenCopy (optsFmt o) q sts (coreCycles o sts) t of
            Left e -> hPutStrLn stderr (maybe "" id gold ++ ": " ++ e) >> exitFailure
            Right g -> writeFile (out </> "golden.txt") g >> pure (Just ())
  goldOut0 <- write o0
  -- A CNN's cycle counts come from a simulation of the files just written.
  (o, goldOut) <-
    if isCnn sts && isNothing (oCycles o0)
      then do
        putStrLn ("measuring the cycle counts in simulation (make measure GEN_DIR=" ++ out ++ ") ...")
        (code, sout, serr) <- readProcessWithExitCode "make" ["-s", "--no-print-directory", "measure", "GEN_DIR=" ++ out] ""
        cyc <- case (code, [(l, t) | ["latency", ls, "throughput", ts] <- map words (lines sout), Just l <- [readMaybe ls], Just t <- [readMaybe ts]]) of
          (ExitSuccess, [c]) -> pure c
          _ -> hPutStrLn stderr ("make measure failed:\n" ++ sout ++ serr ++ measureHint) >> exitFailure
        core <-
          if oTop o0 == TopNNCore
            then do
              _ <- write o0 {oCycles = Just cyc}
              putStrLn ("measuring CYCLES over the bus (make measure-avalon GEN_DIR=" ++ out ++ ") ...")
              (code', sout', serr') <- readProcessWithExitCode "make" ["-s", "--no-print-directory", "measure-avalon", "GEN_DIR=" ++ out] ""
              case (code', [c | ["cycles", cs] <- map words (lines sout'), Just c <- [readMaybe cs]]) of
                (ExitSuccess, [c]) -> pure (Just c)
                _ -> hPutStrLn stderr ("make measure-avalon failed:\n" ++ sout' ++ serr' ++ measureHint) >> exitFailure
            else pure Nothing
        let o' = o0 {oCycles = Just cyc, oCoreCycles = core}
        g <- write o'
        pure (o', g)
      else pure (o0, goldOut0)
  mapM_ (putStrLn . ("note: " ++)) notes
  forM_ (numberStages sts) $ \(k, st) -> putStrLn (describeStage k st)
  putStrLn (fmtName (optsFmt o) ++ ", network hash 0x" ++ showHex (netHashOps (optsFmt o) q) ""
            ++ ", throughput 1 vector / " ++ show (netThroughput o sts) ++ " cycles"
            ++ ", latency " ++ show (netLatency o sts) ++ " cycles" ++ (if not (isCnn sts) then "" else if isNothing (oCycles o0) then " (measured)" else " (given with --cycles)"))
  putStrLn ("wrote " ++ (out </> (oModule o ++ ".hs")) ++ (if oTop o == TopNNCore then ", " ++ (out </> "NNCore.hs") else "")
            ++ " and " ++ show (2 * length (macFolds sts)) ++ " ROM files"
            ++ (if qnet then ", " ++ (out </> "network.qnet") else "")
            ++ maybe "" (const (", " ++ (out </> "golden.txt") ++ " (CYCLES " ++ show (coreCycles o sts) ++ ")")) goldOut)
  where
    measureHint =
      "\nMeasuring runs in the current directory and needs a checkout of the fixfold repository"
        ++ " (its Makefile and clash/tests), which the Hackage packages do not include."
        ++ " Run generate there, or give the counts with --cycles L,T[,C]."
    numberStages = go 0
      where
        go _ [] = []
        go k (st@SPool {} : rest) = (k, st) : go k rest
        go k (st : rest) = (k, st) : go (k + 1) rest

-- | The importer and quantization against a golden file: hash, every output
-- and the argmax of every vector, with the integer model of the hardware.
check :: FilePath -> FilePath -> Fmt -> IO ()
check path goldPath fmt = do
  m <- readModel path
  txt <- readFile goldPath
  let result = do
        (ops, notes) <- toNet (mGraph m)
        g <- either (\e -> Left (goldPath ++ ": " ++ e)) Right (parseGolden txt)
        let q = quantizeNet fmt ops
        checkInputs fmt goldPath q [x | (x, _, _) <- gVectors g]
        Right (checkGolden fmt q g, notes)
  case result of
    Left err -> hPutStrLn stderr (path ++ ": " ++ err) >> exitFailure
    Right (r, notes) -> do
      mapM_ (putStrLn . ("note: " ++)) notes
      putStrLn ("hash     : " ++ rWant r ++ (if rHashOk r then " = golden file" else " /= golden file (other network or format)"))
      putStrLn ("vectors  : " ++ show (rExact r) ++ "/" ++ show (rTotal r) ++ " bit-exact, argmax "
                ++ show (rArgmax r) ++ "/" ++ show (rTotal r))
      forM_ (rFirstBad r) $ \(k, o, y) ->
        putStrLn ("  vector " ++ show k ++ ": expected " ++ show o ++ "\n            got      " ++ show y)
      let ok = rHashOk r && rExact r == rTotal r && rArgmax r == rTotal r && rTotal r > 0
      putStrLn (if ok then "PASS" else "FAIL")
      if ok then pure () else exitFailure

-- | Options of check and golden: the format (--frac, --bits) and --out.
goldArgs :: [String] -> (Fmt, Maybe FilePath) -> Either String (Fmt, Maybe FilePath)
goldArgs opts (fmt, out) = case opts of
  [] -> maybe (Right (fmt, out)) Left (fmtProblem fmt)
  "--frac" : v : rest | Just n <- readMaybe v -> goldArgs rest (fmt {fmtFrac = n}, out)
  "--bits" : v : rest | Just n <- readMaybe v -> goldArgs rest (fmt {fmtBits = n}, out)
  "--out" : o : rest -> goldArgs rest (fmt, Just o)
  a : _ -> Left ("unknown argument " ++ show a ++ "\n\n" ++ usage)

-- | Every input vector has the network's length, every value is in the format's range.
checkInputs :: Fmt -> FilePath -> [QOp] -> [[Int]] -> Either String ()
checkInputs fmt file q xs = do
  let nIn = case q of l : _ -> qOpIn l; [] -> 0
  case [length x | x <- xs, length x /= nIn] of
    [] -> Right ()
    n : _ -> Left (file ++ ": a vector has " ++ show n ++ " inputs, the network " ++ show nIn)
  case [(k, v) | (k, x) <- zip [1 :: Int ..] xs, v <- take 1 (filter (not . inRange fmt) x)] of
    [] -> Right ()
    (k, v) : _ -> Left (file ++ ": vector " ++ show k ++ " has the input " ++ show v ++ ", outside " ++ fmtName fmt
                        ++ " (" ++ show (fmtBits fmt) ++ " bits)")

-- | A golden file of the reference model ('Gen.Quant.forwardNet') on the
-- input vectors of an existing golden file (stdout or --out).
golden :: FilePath -> FilePath -> (Fmt, Maybe FilePath) -> IO ()
golden path inPath (fmt, out) = do
  m <- readModel path
  txt <- readFile inPath
  let result = do
        (ops, notes) <- toNet (mGraph m)
        g <- either (\e -> Left (inPath ++ ": " ++ e)) Right (parseGolden txt)
        let q = quantizeNet fmt ops
            xs = [x | (x, _, _) <- gVectors g]
        checkInputs fmt inPath q xs
        Right (renderGolden fmt q xs, notes, q)
  case result of
    Left err -> hPutStrLn stderr (path ++ ": " ++ err) >> exitFailure
    Right (text, notes, q) -> do
      mapM_ (hPutStrLn stderr . ("note: " ++)) notes
      mapM_ (hPutStrLn stderr . describeOp) q
      maybe (putStr text) (\o -> writeFile o text >> hPutStrLn stderr ("wrote " ++ o)) out
  where
    describeOp (QDense l) = "dense " ++ show (qIn l) ++ " -> " ++ show (qOut l) ++ " " ++ actName (qAct l)
    describeOp (QConvOp c) = "conv " ++ show (qcK c) ++ "x" ++ show (qcK c) ++ (if qcP c > 0 then " pad " ++ show (qcP c) else "") ++ ", " ++ show (qcC c) ++ "x" ++ show (qcH c) ++ "x" ++ show (qcW c)
                             ++ " -> " ++ show (qcO c) ++ " channels " ++ actName (qcAct c)
    describeOp (QPool c h w k) = "maxpool " ++ show k ++ "x" ++ show k ++ " on " ++ show c ++ "x" ++ show h ++ "x" ++ show w

inspect :: Model -> IO ()
inspect m = do
  let g = mGraph m
  putStrLn ("producer: " ++ mProducer m)
  putStrLn ("opsets:   " ++ intercalate ", " [(if null d then "ai.onnx" else d) ++ " " ++ show v | (d, v) <- mOpsets m])
  mapM_ (\(k, v) -> putStrLn ("meta:     " ++ k ++ " = " ++ v)) (mMeta m)
  putStrLn ""
  putStrLn "inputs:"
  mapM_ (putStrLn . ("  " ++) . valueInfo) (gInputs g)
  putStrLn "outputs:"
  mapM_ (putStrLn . ("  " ++) . valueInfo) (gOutputs g)
  putStrLn ("constants (" ++ show (M.size (gInits g)) ++ ", " ++ show (sum [product (tDims t) | t <- M.elems (gInits g)]) ++ " values):")
  mapM_ (\(k, t) -> putStrLn ("  " ++ k ++ " " ++ show (tDims t))) (M.toList (gInits g))
  putStrLn ("nodes (" ++ show (length (gNodes g)) ++ "):")
  mapM_ (putStrLn . ("  " ++) . node g) (gNodes g)
  where
    valueInfo (n, s) = n ++ " " ++ maybe "?" shape s
    shape ds = "[" ++ intercalate ", " (map (maybe "?" show) ds) ++ "]"
    node g n =
      describe n ++ "  " ++ intercalate ", " (map (operand g) (nIns n)) ++ " -> " ++ intercalate ", " (nOuts n)
        ++ concat [" " ++ k ++ "=" ++ attr a | (k, a) <- nAttrs n]
    operand g i
      | null i = "-"
      | M.member i (gInits g) = "#" ++ i
      | otherwise = i ++ maybe "" (maybe "" shape) (M.lookup i (gValueInfo g))
    attr a = case a of
      AInt v -> show v
      AFloat v -> show v
      AInts vs -> show vs
      AFloats vs -> show vs
      AStr s -> show s
      ATensor t -> "tensor" ++ show (tDims t)
      AOther -> "?"

cArgs :: [String] -> (FilePath, Fmt, String, Bool) -> Either String (FilePath, Fmt, String, Bool)
cArgs opts (out, f, name, st) = case opts of
  [] -> maybe (Right (out, f, name, st)) Left (fmtProblem f)
  "--out" : d : rest -> cArgs rest (d, f, name, st)
  "--frac" : v : rest | Just n <- readMaybe v -> cArgs rest (out, f {fmtFrac = n}, name, st)
  "--bits" : v : rest | Just n <- readMaybe v -> cArgs rest (out, f {fmtBits = n}, name, st)
  "--stream" : rest -> cArgs rest (out, f, name, True)
  "--name" : v : rest
    | Just e <- cNameProblem v -> Left ("--name " ++ show v ++ ": " ++ e)
    | otherwise -> cArgs rest (out, f, v, st)
  a : _ -> Left ("unknown argument " ++ show a ++ "\n\n" ++ usage)

-- | The network in C ('Gen.C'): DIR/NAME.c and DIR/NAME.h. No Clash, no
-- simulation and no input limit (the 1024 inputs are nn_core's register map).
genC :: FilePath -> (FilePath, Fmt, String, Bool) -> IO ()
genC path (out, fmt, name, stream) = do
  m <- readModel path
  case toNet (mGraph m) of
    Left err -> hPutStrLn stderr (path ++ ": " ++ err) >> exitFailure
    Right (ops, notes) -> do
      let q = quantizeNet fmt ops
          files = renderC stream name (takeFileName path) fmt q
      mapM_ (putStrLn . ("note: " ++)) notes
      forM_ (cTooLarge q) $ \e -> hPutStrLn stderr (path ++ ": " ++ e) >> exitFailure
      when stream $ forM_ (streamProblem q) $ \e -> hPutStrLn stderr (path ++ ": " ++ e) >> exitFailure
      createDirectoryIfMissing True out
      forM_ files $ \(f, text) -> writeFile (out </> f) text
      let (consts, statics, io) = cFootprint stream fmt q
      putStrLn (fmtName fmt ++ ", network hash 0x" ++ showHex (netHashOps fmt q) ""
                ++ ", " ++ show (case q of o : _ -> qOpIn o; [] -> 0) ++ " inputs")
      putStrLn ("memory: " ++ show consts ++ " bytes of constants (weights, biases, tables; flash on AVR), "
                ++ show statics ++ " bytes of static buffers, " ++ show io ++ " bytes for the caller's input"
                ++ (if stream then " row" else "") ++ " and output")
      putStrLn ("wrote " ++ intercalate ", " [out </> f | (f, _) <- files])
