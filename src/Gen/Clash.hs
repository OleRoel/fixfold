-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
-- | Writes the generated part of a design (docs/design.md, "Decisions"): one Clash
-- module with the top level, which wires the hand-written blocks of
-- clash/src/Blocks in layer order, plus two ROM files per dense layer or
-- convolution (one, the biases, for a grouped convolution whose weights are
-- constants in the module, see 'fixedWeights').
--
-- CNNs: a convolution becomes @slidingWindow |> dense |> act
-- |> collect@, with @pad@ in front when it pads (its weights reordered to the window order of
-- 'Blocks.Window'), a grouped convolution (group > 1, e.g. depthwise) the same with
-- 'Blocks.Grouped.grouped' instead of @dense@ (every output reads only its group's
-- inputs of the window, through a generated gather table), max pooling @maxPool@; a dense layer after an image reads
-- one pixel (all channels) per beat, so its weight columns are reordered from
-- ONNX's channel-major (c, y, x) to the stream's pixel-major (y, x, c). The
-- cycle counts of a CNN are not computed here: 'Opts' takes them as measured
-- in simulation (fixfold generate does that itself, see app/Main.hs).
--
-- The generated module is compiled with the blocks on the include path:
--
-- > clash --vhdl -i<fixfold>/clash/src <out>/Net.hs
module Gen.Clash
  ( Opts (..)
  , Top (..)
  , Fold (..)
  , Stage (..)
  , plan
  , render
  , shiftProblem
  , isCnn
  , macFolds
  , macLanes
  , isPool
  , cyclesPerVector
  , latency
  , netLatency
  , netThroughput
  , nncoreCycles
  , coreCycles
  , goldenCopy
  , describeStage
  , optsFmt
  ) where

import Control.Monad (when)
import Data.Bits (countTrailingZeros, (.&.))
import Data.List (intercalate, sortOn)
import qualified Data.Vector.Unboxed as U
import Numeric (showHex)

import Gen.Golden (Golden (..), parseGolden, renderGolden)
import Gen.Quant (Fmt (..), QConv (..), QLayer (..), QOp (..), actTable, convOutH, convOutW, fmtName, netHashOps, qOpIn)
import Onnx.Chain (Act (..), actName)

data Opts = Opts
  { oFrac   :: Int         -- ^ fractional bits f
  , oInBeat :: Maybe Int   -- ^ input values per beat of the first layer (default: 1; an image: its channels)
  , oPe     :: Maybe [Int] -- ^ neurons in parallel per layer (default: all, pe = nOut)
  , oSimd   :: Maybe [Int] -- ^ inputs per cycle per layer (default: 1)
  , oModule :: String      -- ^ name of the generated module (and its file)
  , oTop    :: Top         -- ^ top level(s) to write
  , oSource :: String      -- ^ model file, for the header comment
  , oCycles :: Maybe (Int, Int)
    -- ^ CNNs: (latency, cycles per vector) measured in simulation; Nothing: not yet
    -- measured (both written as 0)
  , oCoreCycles :: Maybe Int
    -- ^ CNNs with --top nncore: CYCLES measured over the bus (with backpressure the
    -- wrapper's input queue loses cycles, so it is more than latency + overhead)
  , oBits   :: Int
    -- ^ value width B (16; less: Blocks.Dense.denseB, the last layer's outputs 16 bit)
  , oShift  :: Maybe Int
    -- ^ shifts and adders instead of multipliers (Blocks.Dense.denseShiftB; every weight 0,
    -- +-2^j or a sum of two such terms); layers with at most this many weight words get them as
    -- constants in the logic instead of a ROM
  }

-- | The number format of the options.
optsFmt :: Opts -> Fmt
optsFmt o = Fmt (oBits o) (oFrac o)

-- | Which top level the design gets. 'TopNet': the stream top level in the
-- network module (entity named after it). 'TopNNCore': in addition module
-- NNCore, the network behind the Avalon-MM register map of 'Blocks.Avalon'
-- (docs/formats.md, section 5), entity @nn_core@, and a @core@ function
-- for simulation.
data Top = TopNet | TopNNCore
  deriving (Eq, Show)

-- | Fold of one dense layer, as the type parameters of 'Blocks.Dense.dense':
-- input in @ni@ beats of @pin@ = q * s values, @s@ of them per cycle; output
-- in @nf@ beats of @pe@. pe * s multipliers.
data Fold = Fold {fNi, fPin, fNf, fPe, fS :: Int}
  deriving (Show)

-- | One group of blocks in the generated chain.
data Stage
  = SDense QLayer Fold
    -- ^ dense layer, weights in the stream's input order
  | SConv Int Int Int Int Int (Int, Int) QLayer Fold
    -- ^ convolution k with zero padding p on the stream's h x w x c image:
    -- @[pad |>] slidingWindow |> dense@ with the layer in window order (k*k*c
    -- inputs, one output per channel); only the top-left (ho, wo) outputs are
    -- computed (the ones later layers use)
  | SGConv Int Int Int Int Int (Int, Int) Int QLayer (U.Vector Int) Fold
    -- ^ grouped convolution (G > 1) k, p, h, w, c, (ho, wo) as 'SConv', then G:
    -- @[pad |>] slidingWindow |> grouped@. The layer has the L = k*k*c/G inputs of
    -- one output (qIn = L, in the window order restricted to its channels), the
    -- vector the window index of each of them (O x L, as the weights); the fold
    -- is one beat of the whole window (fNi 1, fPin k*k*c), nf groups of pe, s of
    -- the L inputs per cycle
  | SPool Int Int Int Int
    -- ^ max pooling k on an h x w image of c channels
  | SWide Int Stage
    -- ^ a convolution or 2 x 2 max pooling at the network's input that takes p (2 or 4)
    -- pixels per beat ('Blocks.Wide'): the convolution with p copies of its
    -- multipliers, the pooling back to one pixel per beat

-- | Where the stream stands between two stages: flat beats of a width, or an
-- image (c channels per pixel beat, h x w).
data Shape = Flat Int | Img Int Int Int

-- | The stage without its 'SWide'.
single :: Stage -> Stage
single st = case st of SWide _ s -> s; _ -> st

isPool :: Stage -> Bool
isPool st = case single st of SPool {} -> True; _ -> False

-- | The pixels per beat a stage takes (1 without 'SWide').
pixels :: Stage -> Int
pixels st = case st of SWide p _ -> p; _ -> 1

isWide :: Stage -> Bool
isWide st = pixels st > 1

isCnn :: [Stage] -> Bool
isCnn = any (\st -> case st of SDense {} -> False; _ -> True)

-- | The folds of the layers with multipliers (dense layers and convolutions).
macFolds :: [Stage] -> [Fold]
macFolds sts = [fd | st <- sts, Just fd <- [foldOf st]]
  where
    foldOf (SDense _ fd) = Just fd
    foldOf (SConv _ _ _ _ _ _ _ fd) = Just fd
    foldOf (SGConv _ _ _ _ _ _ _ _ _ fd) = Just fd
    foldOf SPool {} = Nothing
    foldOf (SWide _ st) = foldOf st

-- | The multipliers of the widest layer (pe * simd; p times that for a
-- convolution that takes p pixels per beat).
macLanes :: [Stage] -> Int
macLanes sts = maximum (1 : [pixels st * fPe fd * fS fd | st <- sts, fd <- macFolds [st]])

-- | The stages of a network, with a fold for every dense layer and
-- convolution (in order: --pe and --simd give one value per such layer).
-- A dense layer's beat width is the previous layer's pe (the first one's
-- --in-beat), after an image it is one pixel (c values).
plan :: Opts -> [QOp] -> Either String [Stage]
plan o ops = do
  pes <- perLayer "--pe" [n | op <- ops, Just n <- [macOuts op]] (oPe o)
  ss <- perLayer "--simd" [1 | op <- ops, Just _ <- [macOuts op]] (oSimd o)
  start <- case ops of
    QDense _ : _ -> Right (Flat (maybe 1 id (oInBeat o)))
    QConvOp c : _ -> image (qcC c) (qcH c) (qcW c)
    QPool c h w _ : _ -> image c h w
    [] -> Left "no layers"
  sts <- go 0 start (zip pes ss) (zip ops (needed ops))
  case reverse sts of
    SDense {} : _ -> if perBeat > 1 then wideFront sts else Right sts
    _ -> Left "the network must end with a dense layer (the generator puts out flat beats)"
  where
    nMac = length [() | op <- ops, Just _ <- [macOuts op]]
    macOuts (QDense l) = Just (qOut l)
    macOuts (QConvOp c) = Just (qcO c)
    macOuts QPool {} = Nothing
    image c h w = case oInBeat o of
      Just n | n `notElem` [c, 2 * c, 4 * c] ->
        Left ("--in-beat " ++ show n ++ ": a network that starts with an image takes one pixel per beat (--in-beat "
              ++ show c ++ ", its channels; the default), two (--in-beat " ++ show (2 * c) ++ ") or four (" ++ show (4 * c) ++ ")")
      _ -> Right (Img c h w)
    inChannels = case ops of
      QConvOp c : _ -> Just (qcC c)
      QPool c _ _ _ : _ -> Just c
      _ -> Nothing
    -- pixels per input beat of an image
    perBeat = case (inChannels, oInBeat o) of
      (Just c, Just n) -> n `div` c
      _ -> 1
    -- Several pixels per beat up to the first pooling ('Blocks.Wide').
    wideFront sts = case sts of
      conv : pool@(SPool 2 _ _ _) : rest | Just (p, w, wo) <- front conv ->
        if p > 0 then no "has no padding"
        else if w `mod` perBeat /= 0 then no ("is on an image whose width is a multiple of " ++ show perBeat)
        else if wo `mod` perBeat /= 0 then no ("has a multiple of " ++ show perBeat ++ " output columns in use (here " ++ show wo ++ ")")
        else Right (SWide perBeat conv : SWide perBeat pool : rest)
      _ -> no "is followed by 2x2 max pooling"
      where
        front st = case st of
          SConv _ p _ w _ (_, wo) _ _ -> Just (p, w, wo)
          SGConv _ p _ w _ (_, wo) _ _ _ _ -> Just (p, w, wo)
          _ -> Nothing
        no what = Left ("--in-beat " ++ maybe "" show (oInBeat o)
                        ++ " (" ++ show perBeat ++ " pixels per beat) needs a network that starts with a convolution that " ++ what)
    -- The stream's image may be smaller than ONNX's (the rows and columns no
    -- later layer uses are not computed, see 'needed'); a dense layer always
    -- gets the whole image.
    go :: Int -> Shape -> [(Int, Int)] -> [(QOp, (Int, Int))] -> Either String [Stage]
    go _ _ _ [] = Right []
    go k sh fs ((op, (nh, nw)) : rest) = case (op, sh, fs) of
      (QDense l, Flat pin, (pe, s) : fs') -> do
        fd <- fold k l pin pe s
        (SDense l fd :) <$> go (k + 1) (Flat pe) fs' rest
      (QDense l, Img c h w, (pe, s) : fs')
        | c * h * w /= qIn l -> Left (layerName k ++ ": internal: the stream has " ++ show (c, h, w) ++ ", the layer " ++ show (qIn l) ++ " inputs")
        | otherwise -> do
            fd <- fold k l c pe s
            (SDense (pixelMajor c h w l) fd :) <$> go (k + 1) (Flat pe) fs' rest
      (QConvOp cv, Img c h w, (pe, s) : fs') | qcG cv > 1 -> do
        let kk = qcK cv
            (l, idx) = groupedOrder cv
            nIn = qIn l
            n = kk * kk * c
        when (pe < 1 || s < 1) $ Left (layerName k ++ ": pe and --simd must be at least 1")
        when (nIn `mod` s /= 0) $
          Left (layerName k ++ ": --simd " ++ show s ++ " does not divide the " ++ show nIn ++ " inputs of each output of the grouped convolution (choose one of "
                ++ intercalate ", " (map show (divisors nIn)) ++ ")")
        when (qOut l `mod` pe /= 0) $
          Left (layerName k ++ ": pe = " ++ show pe ++ " does not divide " ++ show (qOut l) ++ " outputs (choose one of "
                ++ intercalate ", " (map show (divisors (qOut l))) ++ ")")
        (SGConv kk (qcP cv) h w c (nh, nw) (qcG cv) l idx (Fold 1 n (qOut l `div` pe) pe s) :) <$> go (k + 1) (Img (qcO cv) nh nw) fs' rest
      (QConvOp cv, Img c h w, (pe, s) : fs') -> do
        let kk = qcK cv
            l = windowOrder cv
        fd <- fold k l (kk * kk * c) pe s
        (SConv kk (qcP cv) h w c (nh, nw) l fd :) <$> go (k + 1) (Img (qcO cv) nh nw) fs' rest
      (QConvOp _, Flat _, _) -> Left (layerName k ++ ": a convolution after a dense layer is not supported")
      (QPool c _ _ kk, Img _ h w, _) -> (SPool kk h w c :) <$> go k (Img c (h `div` kk) (w `div` kk)) fs rest
      (QPool {}, Flat _, _) -> Left "max pooling after a dense layer is not supported"
      (_, _, []) -> Left "internal: more layers than folds"
    perLayer opt def given = case given of
      Nothing -> Right def
      Just vs
        | length vs == nMac -> Right vs
        | otherwise -> Left (opt ++ " gives " ++ show (length vs) ++ " values for " ++ show nMac ++ " layers")
    fold k l pin pe s
      | pin < 1 || pe < 1 || s < 1 = Left (layerName k ++ ": beat widths and --simd must be at least 1")
      | pin `mod` s /= 0 =
          Left (layerName k ++ ": --simd " ++ show s ++ " does not divide the input beat width " ++ show pin
                ++ " (" ++ (if k == 0 then "--in-beat" else "the pe of the layer before") ++ ")")
      | qIn l `mod` pin /= 0 =
          Left (layerName k ++ ": " ++ show (qIn l) ++ " inputs do not split into beats of " ++ show pin
                ++ " (the beat width is " ++ (if k == 0 then "--in-beat" else "the pe of the layer before") ++ ")")
      | qOut l `mod` pe /= 0 =
          Left (layerName k ++ ": pe = " ++ show pe ++ " does not divide " ++ show (qOut l) ++ " outputs (choose one of "
                ++ intercalate ", " (map show (divisors (qOut l))) ++ ")")
      | otherwise = Right (Fold (qIn l `div` pin) pin (qOut l `div` pe) pe s)

-- | The divisors of n (the choices an error message on a fold offers).
divisors :: Int -> [Int]
divisors n = [d | d <- [1 .. n], n `mod` d == 0]

-- | Per operator the (rows, columns) of its output that later layers use,
-- from the end: a dense layer uses its whole input image, a k x k pooling
-- (stride k, floor) uses k times its used outputs, a k x k convolution
-- (stride 1) its used outputs + k - 1, less its top / left padding p (at most
-- the whole image: the rows below are then the bottom padding). E.g. MNIST network A: conv 28 -> 26,
-- pool -> 13, conv -> 11, pool -> 5 (floor) needs only 10 x 10 of the second
-- convolution, 12 x 12 of the first pooling, 24 x 24 of the first
-- convolution. (0, 0) for dense layers.
needed :: [QOp] -> [(Int, Int)]
needed = snd . foldr step (Nothing, [])
  where
    step op (req, acc) = case op of
      QDense _ -> (Nothing, (0, 0) : acc)
      QPool _ h w k ->
        let (nh, nw) = maybe (h `div` k, w `div` k) id req
         in (Just (nh * k, nw * k), (nh, nw) : acc)
      QConvOp c ->
        let (k, p) = (qcK c, qcP c)
            (nh, nw) = maybe (convOutH c, convOutW c) id req
         in (Just (min (qcH c) (nh + k - 1 - p), min (qcW c) (nw + k - 1 - p)), (nh, nw) : acc)

-- | A convolution as a dense layer on its windows: input (i*k + j)*c + ch
-- (window order of 'Blocks.Window') from ONNX's weight [o][ch][i][j].
windowOrder :: QConv -> QLayer
windowOrder (QConv c _ _ o k _ _ act wt b) = QLayer n o act (U.generate (o * n) w') b
  where
    n = k * k * c
    w' ix =
      let (oc, col) = ix `divMod` n
          (pos, ch) = col `divMod` c
          (i, j) = pos `divMod` k
       in wt U.! (((oc * c + ch) * k + i) * k + j)

-- | A grouped convolution (G groups) on its windows: output oc reads the
-- L = k*k*(C/G) inputs of its group, in window order (position major, its
-- channels minor): input e = pos*(C/G) + cl of oc is window index
-- pos*C + c0 + cl (c0 the group's first channel), its weight ONNX's
-- [oc][cl][i][j] (pos = i*k + j). Returns the layer (qIn = L) and the window
-- indices (O x L).
groupedOrder :: QConv -> (QLayer, U.Vector Int)
groupedOrder (QConv c _ _ o k _ g act wt b) = (QLayer l o act (U.generate (o * l) w') b, U.generate (o * l) ix)
  where
    cg = c `div` g
    l = k * k * cg
    split i = let (oc, e) = i `divMod` l; (pos, cl) = e `divMod` cg in (oc, pos, cl)
    w' i = let (oc, pos, cl) = split i; (ii, jj) = pos `divMod` k in wt U.! (((oc * cg + cl) * k + ii) * k + jj)
    ix i = let (oc, pos, cl) = split i in pos * c + (oc `div` (o `div` g)) * cg + cl

-- | A dense layer after an image: input (y*w + x)*c + ch of the stream
-- (pixel major) from ONNX's Flatten order ch*h*w + y*w + x.
pixelMajor :: Int -> Int -> Int -> QLayer -> QLayer
pixelMajor c h w l = l {qW = U.generate (qOut l * n) w'}
  where
    n = c * h * w
    w' ix =
      let (o, col) = ix `divMod` n
          (pos, ch) = col `divMod` c
       in qW l U.! (o * n + ch * h * w + pos)

-- | Cycles between vectors of one layer without stalls (its throughput, see
-- 'Blocks.Dense': the groups follow each other without a gap, and loading
-- overlaps with computing the vector before). For the folds of 'Blocks.Dense'
-- (dense layers, convolutions); a grouped convolution's fold has the whole
-- window as its input, so its cycles per window are 'groupedCycles'.
cyclesPerVector :: Fold -> Int
cyclesPerVector fd = max (fNf fd * (fNi fd * fPin fd `div` fS fd)) (fNi fd)

-- | Pipeline stages of 'Blocks.Dense' after a group's last read ('Blocks.Dense.stages').
stagesOf :: Fold -> Int
stagesOf fd = if fS fd == 1 then 4 else 5

-- | Cycles from the first input beat of a vector to the last output beat of
-- the network, inclusive, when the source delivers one beat per cycle and the
-- sink is always ready. Steps through the schedule of 'Blocks.Dense' for one
-- vector (computing starts on the partly loaded input):
--
-- * input beat w accepted in cycle a(w) can be read from cycle a(w) + 1 on;
-- * one read (slice) per cycle; group g's beat is taken @stages@ cycles after
--   its last read, and group g+1 reads from the cycle after that last read
--   (the output queue of 'Blocks.Dense' is deep enough for that);
-- * a layer's output beats are the next layer's input beats.
latency :: [Fold] -> Int
latency folds = case folds of
  [] -> 0
  f0 : _ -> U.last (foldl (flip layerOut) (U.enumFromN 0 (fNi f0)) folds) + 1

-- | Cycles in which a layer's output beats are taken, given those of its input beats.
layerOut :: Fold -> U.Vector Int -> U.Vector Int
layerOut fd arr = U.fromList (groups (fNf fd) (U.head arr + 1))
  where
    q = fPin fd `div` fS fd
    rdWords = [w | w <- [0 .. fNi fd - 1], _ <- [1 .. q]] -- input word of every read of a group
    groups :: Int -> Int -> [Int]
    groups 0 _ = []
    groups n t0 =
      let lastRead = foldl (\t w -> max (t + 1) (arr U.! w + 1)) (t0 - 1) rdWords
       in lastRead + stagesOf fd : groups (n - 1) (lastRead + 1)

-- | Blocks.Avalon.avalonOverhead (this package has no Clash dependency;
-- make golden-avalon fails if the two differ).
avalonOverheadCycles :: Int
avalonOverheadCycles = 3

-- | Latency of the network (see 'latency'): computed for dense chains, the
-- measured value for CNNs (0 while not measured).
netLatency :: Opts -> [Stage] -> Int
netLatency o sts
  | isCnn sts = maybe 0 fst (oCycles o)
  | otherwise = latency (macFolds sts)

-- | Cycles between vectors without stalls: the slowest layer for dense
-- chains, measured for CNNs (0 while not measured).
netThroughput :: Opts -> [Stage] -> Int
netThroughput o sts
  | isCnn sts = maybe 0 snd (oCycles o)
  | otherwise = maximum (map cyclesPerVector (macFolds sts))

-- | CYCLES of the nn_core top level ('TopNNCore') for every inference of a
-- dense chain (computed): latency + the wrapper's overhead.
nncoreCycles :: Int -> Int
nncoreCycles lat = lat + avalonOverheadCycles

-- | CYCLES of the nn_core top level: computed for dense chains, measured
-- over the bus for CNNs (0 while not measured).
coreCycles :: Opts -> [Stage] -> Int
coreCycles o sts
  | isCnn sts = maybe 0 id (oCoreCycles o)
  | otherwise = nncoreCycles (netLatency o sts)

-- | A golden file for the nn_core top level (docs/formats.md, section 3),
-- with the core's @cycles@ (CYCLES) and @lanes@ (its widest layer's MACs).
-- If the file's hash is the network's, its vectors are kept; otherwise the
-- outputs are computed from the file's inputs ('renderGolden'), which must
-- have the network's number of inputs.
goldenCopy :: Fmt -> [QOp] -> [Stage] -> Int -> String -> Either String String
goldenCopy fmt ops sts cycles txt
  | [h | ["hash", h] <- map words ls] == [want] = Right (unlines (map fix ls))
  | otherwise = do
      g <- parseGolden txt
      let xs = [x | (x, _, _) <- gVectors g]
          nIn = case ops of op : _ -> qOpIn op; [] -> 0
      when (any ((/= nIn) . length) xs) $
        Left ("its input vectors do not have the network's " ++ show nIn ++ " inputs")
      Right (unlines (map fix (lines (renderGolden fmt ops xs))))
  where
    want = "0x" ++ showHex (netHashOps fmt ops) ""
    ls = lines txt
    fix l = case words l of
      ["cycles", _] -> "cycles " ++ show cycles
      ["lanes", _] -> "lanes " ++ show (macLanes sts)
      _ -> l

-- | One line on a stage (generate's report).
describeStage :: Int -> Stage -> String
describeStage k st = case st of
  SDense l fd ->
    layerName k ++ ": dense " ++ show (qIn l) ++ " -> " ++ show (qOut l) ++ " " ++ actName (qAct l)
      ++ ", in " ++ show (fNi fd) ++ " x " ++ show (fPin fd) ++ ", pe " ++ show (fPe fd) ++ " x " ++ show (fNf fd)
      ++ " groups, simd " ++ show (fS fd) ++ " (" ++ show (fPe fd * fS fd) ++ " MACs), "
      ++ show (cyclesPerVector fd) ++ " cycles per vector"
  SConv kk p h w c (ho, wo) l fd ->
    layerName k ++ ": conv " ++ show kk ++ "x" ++ show kk ++ padText p ++ ", " ++ show c ++ "x" ++ show h ++ "x" ++ show w
      ++ " -> " ++ show (qOut l) ++ "x" ++ show ho ++ "x" ++ show wo ++ " " ++ actName (qAct l) ++ ", pe " ++ show (fPe fd) ++ " x " ++ show (fNf fd)
      ++ " groups, simd " ++ show (fS fd) ++ " (" ++ show (fPe fd * fS fd) ++ " MACs), "
      ++ show (cyclesPerVector fd) ++ " cycles per pixel, " ++ show (ho * wo) ++ " pixels"
      ++ (let (fh, fw) = (h + 2 * p - kk + 1, w + 2 * p - kk + 1)
           in if (ho, wo) /= (fh, fw) then " (of " ++ show (fh * fw) ++ ": the rest is not used)" else "")
  SGConv kk p h w c (ho, wo) g l _ fd ->
    layerName k ++ ": conv " ++ show kk ++ "x" ++ show kk ++ padText p ++ " group " ++ show g ++ ", " ++ show c ++ "x" ++ show h ++ "x" ++ show w
      ++ " -> " ++ show (qOut l) ++ "x" ++ show ho ++ "x" ++ show wo ++ " " ++ actName (qAct l) ++ ", pe " ++ show (fPe fd) ++ " x " ++ show (fNf fd)
      ++ " groups, simd " ++ show (fS fd) ++ " of " ++ show (qIn l) ++ " inputs (" ++ show (fPe fd * fS fd) ++ " MACs), "
      ++ show (groupedCycles l fd) ++ " cycles per pixel, " ++ show (ho * wo) ++ " pixels"
      ++ (if fixedWeights l then ", weights fixed (0, +-2^j) in the logic" else "")
      ++ (let (fh, fw) = (h + 2 * p - kk + 1, w + 2 * p - kk + 1)
           in if (ho, wo) /= (fh, fw) then " (of " ++ show (fh * fw) ++ ": the rest is not used)" else "")
  SPool kk h w c -> "maxpool " ++ show kk ++ "x" ++ show kk ++ " on " ++ show c ++ "x" ++ show h ++ "x" ++ show w
  SWide p s -> describeStage k s ++ wideText p s

-- | What 'SWide' adds to a stage's description.
wideText :: Int -> Stage -> String
wideText p s = case s of
  SPool {} -> ", " ++ show p ++ " pixels per beat"
  _ -> ", " ++ show p ++ " times (" ++ show p ++ " pixels per beat)"

-- | Cycles per window of a grouped convolution ('Blocks.Grouped'): nf groups of
-- t = L / s reads.
groupedCycles :: QLayer -> Fold -> Int
groupedCycles l fd = fNf fd * (qIn l `div` fS fd)

-- | " pad p" for a padded convolution.
padText :: Int -> String
padText p = if p > 0 then " pad " ++ show p else ""

layerName :: Int -> String
layerName k = "layer " ++ show k

-- | All weights 0 or +-2^j: a product is the input shifted, negated or nothing.
fixedWeights :: QLayer -> Bool
fixedWeights l = U.all (\v -> v == 0 || isPow2 (abs v)) (qW l)
  where isPow2 v = v > 0 && v .&. (v - 1) == 0

-- | A weight 0 or +-2^j as Blocks.Grouped's shift code: 0, j + 1 for 2^j, -(j + 1) for -2^j.
pow2Code :: Int -> Int
pow2Code 0 = 0
pow2Code v = signum v * (countTrailingZeros (abs v) + 1)

-- | A weight of B bits as two terms 0 or +-2^j that fit B bits too, given by their shift
-- codes ('pow2Code'), if it is such a sum: with as few negative terms as possible, a single
-- negative one first (Blocks.Fixed.shift2 needs no second carry then).
shiftTerms :: Int -> Int -> Maybe (Int, Int)
shiftTerms b v =
  case sortOn negatives [(x, v - x) | x <- 0 : concat [[negate p, p] | p <- map (2 ^) [0 .. b - 1]], term x, term (v - x)] of
    (x, y) : _ -> Just (pow2Code (min x y), pow2Code (max x y))
    [] -> Nothing
  where
    term u = (u == 0 || abs u .&. (abs u - 1) == 0) && u < 2 ^ (b - 1) && u >= negate (2 ^ (b - 1))
    negatives (x, y) = length (filter (< 0) [x, y])

-- | Bits of a shift code for weights of B bits: codes -2^(c-1) .. 2^(c-1) - 1 reach every
-- power of two that fits B bits.
shiftBits :: Int -> Int
shiftBits b = if b <= 8 then 4 else 5

-- | Why a network cannot be built with shifts and adders ('oShift').
shiftProblem :: Opts -> [Stage] -> Maybe String
shiftProblem o sts = case (oShift o, [p | (k, st) <- zip [0 ..] (filter (not . isPool . single) sts), Just p <- [bad k (single st)]]) of
  (Just _, p : _) -> Just ("--shift-add: " ++ p)
  _ -> Nothing
  where
    bad :: Int -> Stage -> Maybe String
    bad k st = case st of
      SDense l _ -> terms k l
      SConv _ _ _ _ _ _ l _ -> terms k l
      SGConv _ _ _ _ _ _ _ l _ _ | not (fixedWeights l) -> Just (layerName k ++ " is a grouped convolution with weights other than 0 and +-2^j")
      _ -> Nothing
    terms k l = case [w | w <- U.toList (qW l), shiftTerms (oBits o) w == Nothing] of
      w : _ -> Just (layerName k ++ " has the weight " ++ show w ++ " / 2^" ++ show (oFrac o) ++ ", not a sum of two terms 0 or +-2^j")
      [] -> Nothing

-- | The files of the design: (file name, contents).
render :: Opts -> [QOp] -> [Stage] -> [(FilePath, String)]
render o ops sts =
  (oModule o ++ ".hs", top)
    : [("NNCore.hs", nncore) | oTop o == TopNNCore]
    ++ concat [[(romName k "weights", weightRom k l fd) | k `notElem` fixedKs, k `notElem` tabledKs] ++ [(romName k "biases", biasRom l fd)] | (k, l, fd) <- zip3 [0 ..] layers folds]
  where
    -- the layers with multipliers, as dense layers in the stream's order, and their folds
    macs = [(l, fd) | st <- sts, Just (l, fd) <- [mac st]]
    mac (SDense l fd) = Just (l, fd)
    mac (SConv _ _ _ _ _ _ l fd) = Just (l, fd)
    mac (SGConv _ _ _ _ _ _ _ l _ fd) = Just (l, fd)
    mac SPool {} = Nothing
    mac (SWide _ st) = mac st
    layers = map fst macs
    folds = map snd macs
    lat = netLatency o sts
    cnn = isCnn sts
    nncore = unlines
      [ "{-# LANGUAGE NoImplicitPrelude #-}"
      , ""
      , "-- | Generated by fixfold from " ++ oSource o ++ ". Do not edit."
      , "-- Output of fixfold: use it, and the hardware built from it, under terms of your choice"
      , "-- (fixfold Output Exception)."
      , "--"
      , "-- The network of " ++ oModule o ++ " behind fixfold's Avalon-MM register map"
      , "-- (Blocks.Avalon, docs/formats.md section 5): entity nn_core, a 32-bit slave with"
      , "-- 12-bit word addresses, read latency 1."
      , if cnn
          then "-- CYCLES of every inference: " ++ show (coreCycles o sts) ++ " (measured over the bus; network latency "
                 ++ show lat ++ ", plus the wrapper's queue under backpressure)."
          else "-- CYCLES of every inference: " ++ show (nncoreCycles lat) ++ " (network latency " ++ show lat
                 ++ " + Blocks.Avalon.avalonOverhead)."
      , "module NNCore (topEntity, core, expectedCycles, cyclesMeasured) where"
      , ""
      , "import Clash.Prelude"
      , ""
      , "import Blocks.Avalon (Header (..), nnCoreAvalon)"
      , "import Blocks.Domain (Dom100)"
      , "import qualified " ++ oModule o ++ " as N"
      , ""
      , if cnn
          then "-- | CYCLES register value of every inference, measured over the bus (fixfold generate, Blocks.Measure)"
          else "-- | CYCLES register value of every inference: N.latencyCycles + Blocks.Avalon.avalonOverhead"
      , "-- (a literal, so build scripts can read it; make golden-avalon checks both)."
      , "expectedCycles :: Int"
      , "expectedCycles = " ++ show (coreCycles o sts)
      , ""
      , "-- | Whether expectedCycles was measured (CNN) rather than computed from N.latencyCycles."
      , "cyclesMeasured :: Bool"
      , "cyclesMeasured = " ++ show cnn
      , ""
      , "core"
      , "  :: HiddenClockResetEnable dom"
      , "  => Signal dom (BitVector 12) -> Signal dom Bit -> Signal dom Bit"
      , "  -> Signal dom (BitVector 32) -> Signal dom (BitVector 32)"
      , "core = nnCoreAvalon @N.InBeats @_ @N.OutBeats @_ @N.InPlane hdr N.net"
      , "  where"
      , "    hdr = Header (fromInteger N.netHash) (fromIntegral N.fracBits) (fromIntegral N.valueBits) (fromIntegral N.layerCount)"
      , "                 (fromIntegral (min 255 N.maxMacs))"
      , ""
      , "topEntity"
      , "  :: Clock Dom100 -> Reset Dom100"
      , "  -> Signal Dom100 (BitVector 12) -> Signal Dom100 Bit -> Signal Dom100 Bit"
      , "  -> Signal Dom100 (BitVector 32) -> Signal Dom100 (BitVector 32)"
      , "topEntity clk rst = withClockResetEnable clk rst enableGen core"
      , "{-# OPAQUE topEntity #-}"
      , "{-# ANN topEntity"
      , "  (Synthesize"
      , "    { t_name   = \"nn_core\""
      , "    , t_inputs = [ PortName \"clk\", PortName \"reset\""
      , "                 , PortName \"avs_address\", PortName \"avs_read\""
      , "                 , PortName \"avs_write\", PortName \"avs_writedata\" ]"
      , "    , t_output = PortName \"avs_readdata\""
      , "    }) #-}"
      ]
    romName :: Int -> String -> FilePath
    romName k what = oModule o ++ ".layer" ++ show k ++ "." ++ what
    fmt = optsFmt o
    bits = oBits o
    hash = netHashOps fmt ops
    -- the type of a value in the generated code (B bits; the outputs are always Value)
    valT = if bits == 16 then "Value" else "(Signed " ++ show bits ++ ")"
    lastMacK = length layers - 1
    -- shifts and adders: per layer the weight ROM as pairs of shift codes, or (few words) constants
    codeBits = shiftBits bits
    shiftWords l fd = [[pair (maybe (0, 0) id (shiftTerms bits w)) | w <- row] | row <- weightRows l fd]
    pair (a, b) = let m = 2 ^ codeBits; v = (a `mod` m) * m + b `mod` m in if v >= m * m `div` 2 then v - m * m else v
    shiftTabled l fd = maybe False (length (weightRows l fd) <=) (oShift o)
    denseMacs = [(k, l, fd) | (k, l, fd) <- zip3 [0 ..] layers folds, k `notElem` groupedKs]
    groupedKs = [k | (k, SGConv {}) <- numbered1]
    tabledKs = [k | (k, l, fd) <- denseMacs, shiftTabled l fd]
    shiftName k = "shifts" ++ show k
    shiftLines = concat
      [ [ ""
        , "-- | " ++ layerName k ++ ": the weights as pairs of shift codes (Blocks.Fixed.shift2; layout as the weight ROM)."
        , shiftName k ++ " :: Vec " ++ show (length ws) ++ " (Vec " ++ show (fPe fd * fS fd) ++ " (Signed " ++ show (2 * codeBits) ++ "))"
        , shiftName k ++ " = unconcatI $(listToVecTH ([" ++ intercalate ", " (map show (concat ws)) ++ "] :: [Signed " ++ show (2 * codeBits) ++ "]))" ]
      | (k, l, fd) <- denseMacs, k `elem` tabledKs, let ws = shiftWords l fd ]
    -- (plan: at least one stage, the last one dense)
    lastF = case reverse folds of
      f : _ -> f
      [] -> error "render: no layers"
    -- a multi-channel input image: ONNX's input order is channel-major, the
    -- stream's pixel-major (InPlane, see the generated comment)
    inPlane = case map single sts of
      SConv _ _ h w c _ _ _ : _ | c > 1 -> h * w
      SGConv _ _ h w c _ _ _ _ _ : _ | c > 1 -> h * w
      SPool _ h w c : _ | c > 1 -> h * w
      _ -> 0 :: Int
    perBeat = maximum (1 : map pixels (take 1 sts))
    (inBeats, inWidth) = case map single sts of
      SDense _ fd : _ -> (fNi fd, fPin fd)
      SConv _ _ h w c _ _ _ : _ -> image h w c
      SGConv _ _ h w c _ _ _ _ _ : _ -> image h w c
      SPool _ h w c : _ -> image h w c
      _ -> error "render: no layers"
    image h w c = (h * w `div` perBeat, c * perBeat)
    channels = inWidth `div` perBeat
    acts = map qAct layers
    actImports =
      [ n | (n, used) <- [ ("actS", any (/= Linear) acts), ("leakyRelu", any isLeaky acts)
                         , ("lutAct", not (null tableActs)), ("relu", ReLU `elem` acts) ], used ]
    tableActs = [a | a <- [Sigmoid, Tanh], a `elem` acts]
    tableName a = actName a ++ "Table"
    tableLines = concat
      [ [ ""
        , "-- | " ++ actName a ++ " table (Gen.Quant.actTable, Blocks.Act.lutAct): 1024 entries over [-8, 8)."
        , tableName a ++ " :: Vec 1024 " ++ valT
        , tableName a ++ " = $(listToVecTH ([" ++ intercalate ", " (map show (U.toList tb)) ++ "] :: [" ++ valT ++ "]))" ]
      | a <- tableActs, Just tb <- [actTable fmt a] ]
    isLeaky a = case a of LeakyReLU _ -> True; _ -> False
    -- the convolutions (ordinary and grouped): k, p, h, w, c, (ho, wo), fold
    convs = [(kk, p, h, w, c, hw, fd) | st <- sts, Just (kk, p, h, w, c, hw, fd) <- [convOf st]]
    convOf st = case single st of
      SConv kk p h w c hw _ fd -> Just (kk, p, h, w, c, hw, fd)
      SGConv kk p h w c hw _ _ _ fd -> Just (kk, p, h, w, c, hw, fd)
      _ -> Nothing
    windowImports =
      [ n | (n, used) <- [ ("collect", or [fNf fd > 1 | (_, _, _, _, _, _, fd) <- convs]), ("maxPool", or [isPool st && not (isWide st) | st <- sts])
                         , ("pad", or [p > 0 | (_, p, _, _, _, _, _) <- convs])
                         , ("slidingWindow", or [not (cropped st) | st <- sts, not (isWide st), Just _ <- [convOf st]])
                         , ("slidingWindowCrop", or [cropped st | st <- sts, not (isWide st), Just _ <- [convOf st]]) ], used ]
    cropped st = case convOf st of
      Just (kk, p, h, w, _, (ho, wo), _) -> (ho, wo) /= (h + 2 * p - kk + 1, w + 2 * p - kk + 1)
      Nothing -> False
    groupedUsed = or [True | SGConv {} <- map single sts]
    -- the grouped blocks used: with ROM weights, with fixed weights (and their codes' type)
    groupedImports =
      [if bits == 16 then "grouped" else "groupedB" | or [k `notElem` fixedKs | (k, SGConv {}) <- numbered1]]
        ++ (if null fixedKs then [] else [if bits == 16 then "groupedFixed" else "groupedFixedB", "Pow2"])
    -- grouped layers whose weights are all 0 or +-2^j (a fixed basis, e.g. DCT kernels):
    -- Blocks.Grouped.groupedFixed with the weights as constant shift codes: no multipliers,
    -- the products are wiring
    fixedKs = [k | (k, SGConv _ _ _ _ _ _ _ l _ _) <- numbered1, fixedWeights l]
    codesName k = "codes" ++ show k
    fixedLines = concat
      [ [ ""
        , "-- | " ++ layerName k ++ ": the weights, all 0 or +-2^j, as shift codes (Blocks.Grouped.Pow2: 0, j + 1 for 2^j,"
        , "-- -(j + 1) for -2^j; layout as the weight ROM)."
        , codesName k ++ " :: Vec " ++ show (nf * t) ++ " (Vec " ++ show (pe * sd) ++ " Pow2)"
        , codesName k ++ " = unconcatI $(listToVecTH ([" ++ intercalate ", " (map (show . pow2Code) (concat (weightRows l fd))) ++ "] :: [Pow2]))" ]
      | (k, SGConv _ _ _ _ _ _ _ l _ fd@(Fold _ _ nf pe sd)) <- numbered1, k `elem` fixedKs, let t = qIn l `div` sd ]
    gatherName k = "gather" ++ show k
    gatherLines = concat
      [ [ ""
        , "-- | " ++ layerName k ++ ": the window index of every product (Blocks.Grouped's gather table)."
        , gatherName k ++ " :: Vec " ++ show (nf * t) ++ " (Vec " ++ show (pe * sd) ++ " (Index " ++ show n ++ "))"
        , gatherName k ++ " = unconcatI (map fromIntegral $(listToVecTH ([" ++ intercalate ", " (map show (gatherTable l idx fd)) ++ "] :: [Int])))" ]
      | (k, SGConv _ _ _ _ _ _ _ l idx fd@(Fold _ n nf pe sd)) <- numbered1, let t = qIn l `div` sd ]
    inT = "Vec " ++ show inWidth ++ " " ++ valT
    outT = "Vec " ++ show (fPe lastF) ++ " Value"

    top = unlines $
      [ "{-# LANGUAGE NoImplicitPrelude #-}"
      , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}"
      , "{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}"
      , ""
      , "-- | Generated by fixfold from " ++ oSource o ++ ". Do not edit."
      , "-- Output of fixfold: use it, and the hardware built from it, under terms of your choice"
      , "-- (fixfold Output Exception)."
      , "--"
      , "-- " ++ fmtName fmt ++ (if bits /= 16 then " (outputs 16 bit)" else "") ++ ", network hash 0x" ++ showHex hash "" ++ " (docs/formats.md)."
      , "-- Input: " ++ show inBeats ++ " beats of width " ++ show inWidth ++ " per vector; output: "
          ++ show (fNf lastF) ++ " beats of width " ++ show (fPe lastF) ++ "."
      , "--"
      ]
      ++ headerLines
      ++ [ "module " ++ oModule o
             ++ " (topEntity, net, InBeats, OutBeats, InPlane, netHash, fracBits, valueBits, layerCount, maxMacs, throughputCycles, latencyCycles) where"
         , ""
         , "import Clash.Prelude"
         , ""
         ]
      ++ [ "import Blocks.Act (" ++ intercalate ", " actImports ++ ")" | not (null actImports) ]
      ++ [ "import Blocks.Dense (" ++ (if oShift o /= Nothing then "denseShiftB" else if bits == 16 then "dense" else "denseB") ++ ")" ]
      ++ [ "import Blocks.Grouped (" ++ intercalate ", " groupedImports ++ ")" | groupedUsed ]
      ++ [ "import Blocks.Domain (Dom100)"
         , "import Blocks.Fixed (Value)"
         , "import Blocks.Rom (blobRom, " ++ intercalate ", " (romLoaders ++ ["vecRom" | not (null tabledKs)]) ++ ")"
         , "import Blocks.Stream (Block, (|>))"
         ]
      ++ [ "import Blocks.Wide (lanes, maxPoolWide, " ++ (if perBeat > 2 then "narrow, " else "") ++ "windowWide)" | any isWide sts ]
      ++ [ "import Blocks.Window (" ++ intercalate ", " windowImports ++ ")" | not (null windowImports) ]
      ++ [ ""
         , "net :: HiddenClockResetEnable dom => Block dom (" ++ inT ++ ") (" ++ outT ++ ")"
         , "net ="
         ]
      ++ stageLines
      ++ tableLines
      ++ gatherLines
      ++ fixedLines
      ++ shiftLines
      ++ [ ""
         , "-- | The network hash (docs/formats.md, section 2; the hash line of a golden file)."
         , "netHash :: Integer"
         , "netHash = 0x" ++ showHex hash ""
         , ""
         , "-- | Fractional bits f of the Q format."
         , "fracBits :: Int"
         , "fracBits = " ++ show (oFrac o)
         , ""
         , "-- | Value width B (bits) of inputs, weights and inner values; the outputs are 16 bit."
         , "valueBits :: Int"
         , "valueBits = " ++ show bits
         , ""
         , "-- | Input beats per vector (of the input beat width) and output beats per vector."
         , "type InBeats = " ++ show inBeats
         , "type OutBeats = " ++ show (fNf lastF)
         , ""
         , "-- | Input order. 0: input i of the network (ONNX order) is stream value i. Otherwise"
         , "-- the input is an image of " ++ show channels ++ " channels and InPlane pixels per channel: ONNX"
         , "-- input i (channel i div InPlane, pixel i mod InPlane) is value (i mod InPlane) * "
             ++ show channels ++ " + i div InPlane"
         , "-- of the stream, which carries " ++ (if perBeat > 1 then show perBeat ++ " pixels" else "one pixel") ++ " (all channels) per beat. Blocks.Avalon writes"
         , "-- the inputs there, so the bus keeps ONNX's order."
         , "type InPlane = " ++ show inPlane
         , ""
         , "-- | " ++ (if cnn then "Dense layers and convolutions" else "Dense layers") ++ ", and the multipliers of the widest one (pe * simd)."
         , "layerCount, maxMacs :: Int"
         , "layerCount = " ++ show (length layers)
         , "maxMacs = " ++ show (macLanes sts)
         , ""
         , "-- | Expected cycles between vectors, and from a vector's first input beat to its last"
         , if cnn
             then "-- output beat, without stalls (measured by fixfold generate in simulation)."
             else "-- output beat, without stalls (Gen.Clash.cyclesPerVector, Gen.Clash.latency)."
         , "throughputCycles, latencyCycles :: Int"
         , "throughputCycles = " ++ show (netThroughput o sts)
         , "latencyCycles = " ++ show lat
         , ""
         , "topEntity"
         , "  :: Clock Dom100 -> Reset Dom100 -> Enable Dom100"
         , "  -> Signal Dom100 (Maybe (" ++ inT ++ ")) -- ^ input stream"
         , "  -> Signal Dom100 Bool -- ^ ready from downstream"
         , "  -> (Signal Dom100 (Maybe (" ++ outT ++ ")), Signal Dom100 Bool)"
         , "topEntity = exposeClockResetEnable (curry net)"
         , "{-# NOINLINE topEntity #-}"
         , "{-# ANN topEntity"
         , "  (Synthesize"
         , "    { t_name = " ++ show (snake (oModule o))
         , "    , t_inputs = [PortName \"clk\", PortName \"rst\", PortName \"en\", PortName \"in_data\", PortName \"out_ready\"]"
         , "    , t_output = PortProduct \"\" [PortName \"out_data\", PortName \"in_ready\"]"
         , "    }) #-}"
         ]

    -- the stages with the index of their dense layer / convolution (ROM file names)
    numbered = go 0 sts
      where
        go _ [] = []
        go k (st : rest) = (k, st) : go (if isPool st then k else k + 1) rest
    -- the same without the stages' SWide
    numbered1 = [(k, single st) | (k, st) <- numbered]

    headerLines = concat
      [ (case st0 of SWide p _ -> map (++ wideText p st); _ -> id) $ case st of
          SDense l fd ->
            [ "-- " ++ layerName k ++ ": dense " ++ show (qIn l) ++ " -> " ++ show (qOut l) ++ ", " ++ actName (qAct l)
                ++ ", pe " ++ show (fPe fd) ++ ", simd " ++ show (fS fd) ++ ", " ++ show (fPe fd * fS fd) ++ " MACs, "
                ++ show (cyclesPerVector fd) ++ " cycles per vector" ]
          SConv kk p h w c (ho, wo) l fd ->
            [ "-- " ++ layerName k ++ ": conv " ++ show kk ++ "x" ++ show kk ++ padText p ++ ", " ++ show c ++ "x" ++ show h ++ "x" ++ show w
                ++ " -> " ++ show (qOut l) ++ "x" ++ show ho ++ "x" ++ show wo ++ ", " ++ actName (qAct l) ++ ", pe " ++ show (fPe fd) ++ ", simd "
                ++ show (fS fd) ++ ", " ++ show (fPe fd * fS fd) ++ " MACs, " ++ show (cyclesPerVector fd) ++ " cycles per pixel" ]
          SGConv kk p h w c (ho, wo) g l _ fd ->
            [ "-- " ++ layerName k ++ ": conv " ++ show kk ++ "x" ++ show kk ++ padText p ++ " group " ++ show g ++ ", " ++ show c ++ "x" ++ show h ++ "x" ++ show w
                ++ " -> " ++ show (qOut l) ++ "x" ++ show ho ++ "x" ++ show wo ++ ", " ++ actName (qAct l) ++ ", pe " ++ show (fPe fd) ++ ", simd "
                ++ show (fS fd) ++ " of " ++ show (qIn l) ++ ", " ++ show (fPe fd * fS fd) ++ " MACs, " ++ show (groupedCycles l fd) ++ " cycles per pixel"
                ++ (if k `elem` fixedKs then ", weights fixed (0, +-2^j)" else "") ]
          SPool kk h w c -> ["-- maxpool " ++ show kk ++ "x" ++ show kk ++ " on " ++ show c ++ "x" ++ show h ++ "x" ++ show w]
          SWide _ _ -> [] -- st is never one ('single')
      | (k, st0) <- numbered, let st = single st0 ]

    stageLines = concat [stage (j == (0 :: Int)) k st | (j, (k, st)) <- zip [0 ..] numbered]

    stage :: Bool -> Int -> Stage -> [String]
    stage first k st = case st of
      SDense l fd -> denseLines (if first then "  " else "  |> ") k l fd
      SConv kk p h w c (ho, wo) l fd ->
        [ "  " ++ (if first then "" else "|> ") ++ "pad @" ++ show p ++ " @" ++ show h ++ " @" ++ show w ++ " @" ++ show c | p > 0 ]
          ++
        [ "  " ++ (if first && p == 0 then "" else "|> ")
            ++ (if cropped st then "slidingWindowCrop @" else "slidingWindow @") ++ show kk ++ " @" ++ show (h + 2 * p) ++ " @" ++ show (w + 2 * p) ++ " @" ++ show c
            ++ (if cropped st then " @" ++ show ho ++ " @" ++ show wo else "") ]
          ++ denseLines "  |> " k l fd
          ++ ["  |> collect @" ++ show (fNf fd) ++ " @" ++ show (fPe fd) | fNf fd > 1]
      SGConv kk p h w c (ho, wo) _ l _ fd ->
        [ "  " ++ (if first then "" else "|> ") ++ "pad @" ++ show p ++ " @" ++ show h ++ " @" ++ show w ++ " @" ++ show c | p > 0 ]
          ++
        [ "  " ++ (if first && p == 0 then "" else "|> ")
            ++ (if cropped st then "slidingWindowCrop @" else "slidingWindow @") ++ show kk ++ " @" ++ show (h + 2 * p) ++ " @" ++ show (w + 2 * p) ++ " @" ++ show c
            ++ (if cropped st then " @" ++ show ho ++ " @" ++ show wo else "") ]
          ++ groupedLines k l fd
          ++ ["  |> collect @" ++ show (fNf fd) ++ " @" ++ show (fPe fd) | fNf fd > 1]
      SPool kk h w c ->
        ["  " ++ (if first then "" else "|> ") ++ "maxPool @" ++ show kk ++ " @" ++ show h ++ " @" ++ show w ++ " @" ++ show c]
      -- p pixels per beat (always the first two stages): the convolution's layer p times
      SWide p (SPool _ h w c) -> ("  |> maxPoolWide @" ++ show (p `div` 2) ++ " @" ++ show h ++ " @" ++ show w ++ " @" ++ show c)
        : ["  |> narrow @4 @" ++ show (p `div` 2) ++ " @" ++ show c | p > 2]
      SWide p s@(SConv kk _ h w c hw l fd) -> wideLines p kk h w c hw (denseLines "  " k l fd ++ collectLines s)
      SWide p s@(SGConv kk _ h w c hw _ l _ fd) -> wideLines p kk h w c hw (first1 (groupedLines k l fd) ++ collectLines s)
      SWide _ s -> stage first k s
      where
        first1 ls = case ls of
          l : r -> ("  " ++ drop 5 l) : r
          [] -> []
        collectLines s = ["  |> collect @" ++ show (fNf fd) ++ " @" ++ show (fPe fd) | fd <- macFolds [s], fNf fd > 1]

    wideLines :: Int -> Int -> Int -> Int -> Int -> (Int, Int) -> [String] -> [String]
    wideLines p kk h w c (ho, wo) layer =
      [ "  windowWide @" ++ show p ++ " @" ++ show kk ++ concat [" @" ++ show n | n <- [h, w, c, ho, wo]]
      , "  |> lanes @" ++ show p ]
        ++ zipWith (++) ("      ( " : repeat "        ") (map (drop 2) layer)
        ++ ["      )"]

    denseLines :: String -> Int -> QLayer -> Fold -> [String]
    denseLines pre k l (Fold ni pin nf pe s) =
      [ pre ++ denseCall ++ " @" ++ show ni ++ " @" ++ show (pin `div` s)
          ++ " @" ++ show s ++ " @" ++ show nf ++ " @" ++ show pe
      , if k `elem` tabledKs then "      (vecRom " ++ shiftName k ++ ")"
        else "      (blobRom $(" ++ (if shifts then "loadRomB " ++ show (2 * codeBits) ++ " " else romSplice) ++ show (pe * s) ++ " " ++ show (romName k "weights") ++ "))"
      , "      (blobRom $(" ++ romSplice ++ show pe ++ " " ++ show (romName k "biases") ++ "))"
      ]
      ++ actLines k l
      where
        -- the last layer saturates to 16 bits (Gen.Quant.forwardNet)
        outBits = if k == lastMacK then 16 else bits
        shifts = oShift o /= Nothing
        denseCall
          | shifts = "denseShiftB @" ++ show codeBits ++ " @" ++ show (oFrac o) ++ " @" ++ show bits ++ " @" ++ show outBits
          | bits == 16 = "dense @" ++ show (oFrac o)
          | otherwise = "denseB @" ++ show (oFrac o) ++ " @" ++ show bits ++ " @" ++ show outBits

    -- Blocks.Grouped on the window: n window values, nf groups of pe, t reads of s
    groupedLines :: Int -> QLayer -> Fold -> [String]
    groupedLines k l (Fold _ n nf pe s) =
      [ "  |> " ++ call ++ " @" ++ show n ++ " @" ++ show nf ++ " @" ++ show pe ++ " @" ++ show (qIn l `div` s) ++ " @" ++ show s
          ++ " " ++ gatherName k
      , if fixed then "      " ++ codesName k
        else "      (blobRom $(" ++ romSplice ++ show (pe * s) ++ " " ++ show (romName k "weights") ++ "))"
      , "      (blobRom $(" ++ romSplice ++ show pe ++ " " ++ show (romName k "biases") ++ "))"
      ]
      ++ actLines k l
      where
        outBits = if k == lastMacK then 16 else bits
        fixed = k `elem` fixedKs
        name = if fixed then "groupedFixed" else "grouped"
        call
          | bits == 16 = name ++ " @" ++ show (oFrac o)
          | otherwise = name ++ "B @" ++ show (oFrac o) ++ " @" ++ show bits ++ " @" ++ show outBits

    -- the splices used: values of B bits (biases, multiplier weights), shift codes
    romLoaders = if bits == 16 then "loadRom" : ["loadRomB" | oShift o /= Nothing, any (\(k, _, _) -> k `notElem` tabledKs) denseMacs] else ["loadRomB"]
    romSplice = if bits == 16 then "loadRom " else "loadRomB " ++ show bits ++ " "

    -- the activation after layer k
    actLines :: Int -> QLayer -> [String]
    actLines k l =
      case qAct l of
        Linear -> []
        ReLU -> ["  |> actS relu"]
        LeakyReLU sh -> ["  |> actS (leakyRelu @" ++ show sh ++ ")"]
        a -> ["  |> actS (lutAct @" ++ show (oFrac o) ++ " " ++ (if outBits == bits then tableName a else "(map resize " ++ tableName a ++ ")") ++ ")"]
      where
        outBits = if k == lastMacK then 16 else bits

    -- ROM layouts of Blocks.Dense: weights g * nIn/s + c -> W[g*pe + k][c*s + j] (k-major),
    -- biases g -> b[g*pe + k]
    weightRom k l fd = romFile (fPe fd * fS fd) (if oShift o /= Nothing && k `notElem` groupedKs then shiftWords l fd else weightRows l fd)
    weightRows l (Fold _ _ nf pe s) =
        [ [qW l U.! ((g * pe + k) * qIn l + c * s + j) | k <- [0 .. pe - 1], j <- [0 .. s - 1]]
        | g <- [0 .. nf - 1], c <- [0 .. qIn l `div` s - 1] ]
    -- the gather table of a grouped convolution, in the weights' layout (Blocks.Grouped)
    gatherTable l idx (Fold _ _ nf pe s) =
      [idx U.! ((g * pe + k) * qIn l + c * s + j) | g <- [0 .. nf - 1], c <- [0 .. qIn l `div` s - 1], k <- [0 .. pe - 1], j <- [0 .. s - 1]]
    biasRom l (Fold _ _ nf pe _) =
      romFile pe [[qB l U.! (g * pe + k) | k <- [0 .. pe - 1]] | g <- [0 .. nf - 1]]

    -- One line per word. A one-word ROM gets a second, unused line of zeros: Clash
    -- writes a one-word romBlob as VHDL Quartus rejects (see Blocks.Rom.blobRom).
    romFile pe rows = unlines (map (unwords . map show) (rows ++ [replicate pe 0 | length rows == 1]))

    snake = concatMap (\c -> if c `elem` ['A' .. 'Z'] then ['_', toEnum (fromEnum c + 32)] else [c]) . lowerFirst
    lowerFirst (c : cs) | c `elem` ['A' .. 'Z'] = toEnum (fromEnum c + 32) : cs
    lowerFirst cs = cs
