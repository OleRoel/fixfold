-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE MultiWayIf #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fconstraint-solver-iterations=20 #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | Folded dense layer (ONNX Gemm with transB = 1): y = W x + b.
--
-- Type parameters (all known at generation time):
--
-- * @f@: fractional bits of the Q format (8 for Q8.8);
-- * @bi@, @bo@ ('denseB' only; 'dense' is 16 and 16): the width of the inputs,
--   weights and biases, and that of the outputs (they saturate to bo bits);
-- * @ni@, @q@, @s@: the input arrives as @ni@ beats of q * s values
--   (nIn = ni * q * s; q * s is the producer's beat width). @s@ inputs are
--   taken per cycle (SIMD), so a beat holds @q@ slices of @s@;
-- * @nf@, @pe@: @pe@ neurons are computed in parallel, in @nf@ groups
--   (nOut = nf * pe). Each group leaves as one beat of @pe@ values.
--
-- pe * s multipliers in all.
--
-- Schedule: the input RAM has two banks. While the vector in one bank is
-- computed, the next vector is loaded into the other one (ready to upstream is
-- high while the bank being loaded is free). Computing does not wait for the
-- whole vector: it reads any input word written in an earlier cycle, so the
-- first group runs right behind the input and waits only when the input is
-- slower than one slice per cycle. Computing a vector: for each
-- group g one slice of @s@ inputs per cycle, pe * s MACs on it (nIn / s
-- cycles). The groups follow each other without a gap: group g+1 reads in the
-- cycle after group g's last read, while g is still in the pipeline, and the
-- first group of the next vector follows the last one of this vector.
--
-- Finished beats wait in an output queue of 'Depth' entries (a shift register;
-- the head is the beat on the bus). A group starts only while fewer than
-- 'Depth' groups are started and not yet taken, so the queue never overflows
-- when downstream stalls. 'Depth' (1 + ceil (5 / reads per group)) is enough
-- for one read per cycle when downstream is always ready.
--
-- Pipeline of one MAC, one register between stages (so the multipliers, the
-- sum over a slice, the accumulator ('AccOf') and the saturation each get a cycle):
--
-- > t    read address (weight ROM, input RAM, bias ROM)
-- > t+1  data arrives: products x * w (bi x bi bits)  -> sMul   (only for s > 1)
-- > t+2  sum of the slice's s products                -> sProd
-- > t+3  accumulate (start from the bias)             -> sAcc; after the last input -> sFin
-- > t+4  rescale and saturate                         -> output queue (head: the output beat)
--
-- With s = 1 there is nothing to sum: the products go straight to sProd, and
-- the stage (and its registers) disappears. 'stages' is 4 for s = 1, else 5:
-- a group's beat is on the bus @stages@ cycles after its last read.
--
-- Without stalls a vector takes nf * nIn / s cycles of computing; loading
-- (ni <= nIn / s cycles) overlaps with it, so that is also the throughput
-- (when ni = nIn / s, 'cyclesPerVector' in Gen.Clash). The latency from the
-- first input beat to the last output beat is in Gen.Clash 'latency'.
--
-- Weight ROM: nf * nIn / s words of pe * s values, word @g * nIn / s + c@
-- holds @W[g*pe + k][c*s + j]@ for k = 0 .. pe-1, j = 0 .. s-1 (k-major).
-- Bias ROM: nf words, word g holds
-- @b[g*pe + k]@. Arithmetic as 'Blocks.Fixed' (docs/formats.md).
--
-- Weights that are 0, +-2^j or the sum of two such terms: 'denseShiftB', with the
-- weights as shift codes ('Blocks.Fixed.shift2'); shifts and adders instead of
-- multipliers, otherwise the same schedule, layouts and outputs.
module Blocks.Dense (dense, denseB, denseShiftB, stages, Depth) where

import Clash.Prelude
import Data.Maybe (isJust)

import Blocks.Fixed (AccOf, Value, addProd, biasAcc, mulProd, rescale, shift2, sumShift2)
import Blocks.Rom (Rom)
import Blocks.Stream (Block)

-- | Entries of the output queue: 1 + ceil (5 / reads per group), the reads
-- per group being nIn / s = ni * q.
type Depth ni q = 1 + Div (4 + ni * q) (ni * q)

data St pr bi bo ni q s nf pe d = St
  { sFull  :: Vec 2 Bool             -- ^ input bank holds a whole vector not yet computed
  , sWb    :: Index 2                -- ^ bank being loaded
  , sLd    :: Index ni               -- ^ next input beat to store there
  , sRb    :: Index 2                -- ^ bank being computed
  , sG     :: Index nf               -- ^ neuron group being read
  , sIw    :: Index ni               -- ^ input word to read next
  , sLane  :: Index q                -- ^ slice of that word
  , sW     :: Index (ni * q * nf)    -- ^ weight ROM address to read next
  , sInfl  :: Index (d + 1)          -- ^ groups started and not yet taken
  , sPend  :: Maybe (Index q, Bool, Bool)
    -- ^ read issued last cycle, its data arrives now: slice, first and last of the group
  , sMul   :: Maybe (Vec pe (Vec s pr), Maybe (Vec pe (Signed bi)), Bool)
    -- ^ (s > 1) the slice's products per neuron; biases on the first input; last input?
  , sProd  :: Maybe (Vec pe (Signed (bi + bi + s - 1)), Maybe (Vec pe (Signed bi)), Bool)
    -- ^ per neuron the sum of the slice's s products (2 bi - 1 + s bits: no overflow);
    -- the biases on the group's first input; last input?
  , sAcc   :: Vec pe (AccOf bi (ni * q * s))
  , sFin   :: Maybe (Vec pe (AccOf bi (ni * q * s)))     -- ^ finished accumulators of the group, rescaled next
  , sQ     :: Vec d (Vec pe (Signed bo)) -- ^ output queue (d = Depth ni q entries), head first
  , sQn    :: Index (d + 1)          -- ^ beats in the queue
  }
  deriving (Generic, NFDataX)

-- | The 16-bit layer (Q(16-f).f): 'denseB' with bi = bo = 16.
dense
  :: forall f ni q s nf pe dom.
     ( HiddenClockResetEnable dom
     , KnownNat f, KnownNat ni, KnownNat q, KnownNat s, KnownNat nf, KnownNat pe
     , 1 <= ni, 1 <= q, 1 <= s, 1 <= nf, 1 <= pe
     , KnownNat (Depth ni q), 1 <= Depth ni q )
  => Rom dom (ni * q * nf) (Vec (pe * s) Value) -- ^ weights
  -> Rom dom nf (Vec pe Value)                  -- ^ biases
  -> Block dom (Vec (q * s) Value) (Vec pe Value)
dense = denseB @f @16 @16 @ni @q @s @nf @pe

-- | The layer with bi-bit inputs, weights and biases and bo-bit outputs.
denseB
  :: forall f bi bo ni q s nf pe dom.
     ( HiddenClockResetEnable dom
     , KnownNat f, KnownNat bi, KnownNat bo, KnownNat ni, KnownNat q, KnownNat s, KnownNat nf, KnownNat pe
     , 1 <= bi, 1 <= bo, 1 <= ni, 1 <= q, 1 <= s, 1 <= nf, 1 <= pe
     , KnownNat (Depth ni q), 1 <= Depth ni q )
  => Rom dom (ni * q * nf) (Vec (pe * s) (Signed bi)) -- ^ weights
  -> Rom dom nf (Vec pe (Signed bi))                  -- ^ biases
  -> Block dom (Vec (q * s) (Signed bi)) (Vec pe (Signed bo))
denseB = denseWith @f mulProd (sum . map resize)

-- | 'denseB' for weights that are 0, +-2^j or a sum of two such terms, given as
-- pairs of shift codes of c bits ('Blocks.Fixed.shift2'; c = 4 reaches 2^6 and
-- -2^7, all of an 8-bit weight's powers) in the layout of the weight ROM. The same
-- outputs and the same cycles as 'denseB' with the weights themselves.
--
-- With few weight words the codes are best constants ('Blocks.Rom.vecRom'): the
-- shifts are then wiring, or a small multiplexer over the words.
denseShiftB
  :: forall c f bi bo ni q s nf pe dom.
     ( HiddenClockResetEnable dom
     , KnownNat c, KnownNat f, KnownNat bi, KnownNat bo, KnownNat ni, KnownNat q, KnownNat s, KnownNat nf, KnownNat pe
     , 1 <= c, 1 <= bi, 1 <= bo, 1 <= ni, 1 <= q, 1 <= s, 1 <= nf, 1 <= pe
     , KnownNat (Depth ni q), 1 <= Depth ni q )
  => Rom dom (ni * q * nf) (Vec (pe * s) (Signed (c + c))) -- ^ weights: pairs of shift codes
  -> Rom dom nf (Vec pe (Signed bi))                       -- ^ biases
  -> Block dom (Vec (q * s) (Signed bi)) (Vec pe (Signed bo))
denseShiftB = denseWith @f (shift2 @c) sumShift2

-- | The layer with any kind of weight @w@: its product with an input (@pr@,
-- registered when s > 1) and the sum of a slice's s products.
denseWith
  :: forall f bi bo ni q s nf pe w pr dom.
     ( HiddenClockResetEnable dom, NFDataX pr
     , KnownNat f, KnownNat bi, KnownNat bo, KnownNat ni, KnownNat q, KnownNat s, KnownNat nf, KnownNat pe
     , 1 <= bi, 1 <= bo, 1 <= ni, 1 <= q, 1 <= s, 1 <= nf, 1 <= pe
     , KnownNat (Depth ni q), 1 <= Depth ni q )
  => (Signed bi -> w -> pr)
  -> (Vec s pr -> Signed (bi + bi + s - 1))
  -> Rom dom (ni * q * nf) (Vec (pe * s) w)
  -> Rom dom nf (Vec pe (Signed bi))
  -> Block dom (Vec (q * s) (Signed bi)) (Vec pe (Signed bo))
denseWith product' sum' wRom bRom (inp, rdy) = (out, rdyUp)
  where
    (out, rdyUp, wr, wA, bA, xA) = unbundle (mealy step s0 (bundle (inp, rdy, xWord, wRd, bRd)))
    xWord = blockRam (replicate (SNat @(2 * ni)) (repeat 0)) xA wr
    wRd = wRom wA
    bRd = bRom bA

    s0 :: St pr bi bo ni q s nf pe (Depth ni q)
    s0 = St (repeat False) 0 0 0 0 0 0 0 0 Nothing Nothing Nothing (repeat 0) Nothing (repeat (repeat 0)) 0

    depth = natToNum @(Depth ni q) :: Index (Depth ni q + 1)

    -- input RAM address of element word w in bank b
    bankAddr :: Index 2 -> Index ni -> Index (2 * ni)
    bankAddr b w = if b == 0 then resize w else resize w + natToNum @ni

    other :: Index 2 -> Index 2
    other b = if b == 0 then 1 else 0

    step s (i, r, xw, ws, bs) =
      (s', (outBeat, loadReady, wrIn, rdW, rdG, bankAddr rdB rdIw))
      where
        outBeat = if sQn s == 0 then Nothing else Just (sQ s !! (0 :: Index (Depth ni q)))

        -- Loader: fills bank sWb while it is free.
        loadReady = not (sFull s !! sWb s)
        wrIn = case i of
          Just v | loadReady -> Just (bankAddr (sWb s) (sLd s), v)
          _ -> Nothing
        loaded = isJust wrIn && sLd s == maxBound
        (full1, wb1, ld1)
          | loaded = (replace (sWb s) True (sFull s), other (sWb s), 0)
          | isJust wrIn = (sFull s, sWb s, sLd s + 1)
          | otherwise = (sFull s, sWb s, sLd s)

        -- t+1: the data of the read issued last cycle -> products
        mul' = case sPend s of
          Nothing -> Nothing
          Just (lane, firstG, lastG) ->
            let xs = unconcat (SNat @s) xw !! lane
             in Just (map (zipWith product' xs) (unconcat (SNat @s) ws), if firstG then Just bs else Nothing, lastG)

        -- t+2: sum over the slice (s = 1: straight from the products, no register)
        sumIn = if natToNum @s == (1 :: Integer) then mul' else sMul s
        prod' = (\(ps, b, l) -> (map sum' ps :: Vec pe (Signed (bi + bi + s - 1)), b, l)) <$> sumIn

        -- t+3: accumulate; after the group's last input the result goes to sFin
        (acc', fin') = case sProd s of
          Nothing -> (sAcc s, Nothing)
          Just (ps, start, lastG) ->
            let a = zipWith addProd (maybe (sAcc s) (map (biasAcc @f)) start) ps
             in (a, if lastG then Just a else Nothing)

        -- t+4: rescale -> the output queue (behind the beats already there)
        done = map (rescale @f @bo) <$> sFin s
        taken = sQn s /= 0 && r
        (q1, n1) = if taken then (sQ s <<+ repeat 0, sQn s - 1) else (sQ s, sQn s)
        (q2, n2) = case done of
          Nothing -> (q1, n1)
          Just v -> (replace n1 v q1, n1 + 1)

        -- Compute: the vector in bank sRb, group by group, one read per cycle.
        -- Input word w of bank b can be read: the bank is complete, or it is being
        -- loaded and w was written in an earlier cycle.
        avail = sFull s !! sRb s || (sWb s == sRb s && sIw s < sLd s)
        firstI = sIw s == 0 && sLane s == 0
        lastI = sIw s == maxBound && sLane s == maxBound
        issue = avail && (not firstI || sInfl s < depth)
        rdW = sW s
        rdG = sG s
        rdB = sRb s
        rdIw = sIw s

        infl' = sInfl s + (if issue && firstI then 1 else 0) - (if taken then 1 else 0)

        s1 = s { sFull = full1, sWb = wb1, sLd = ld1
               , sPend = if issue then Just (sLane s, firstI, lastI) else Nothing
               , sMul = mul', sProd = prod', sAcc = acc', sFin = fin'
               , sQ = q2, sQn = n2, sInfl = infl' }

        s' | not issue = s1
           | lastI && sG s == maxBound =
               -- last read of the vector: the bank is free for the loader
               s1 { sW = wrap (sW s), sIw = 0, sLane = 0, sG = 0
                  , sFull = replace (sRb s) False full1, sRb = other (sRb s) }
           | lastI = s1 { sW = wrap (sW s), sIw = 0, sLane = 0, sG = sG s + 1 }
           | sLane s == maxBound = s1 { sW = wrap (sW s), sIw = sIw s + 1, sLane = 0 }
           | otherwise = s1 { sW = wrap (sW s), sLane = sLane s + 1 }

    wrap :: (Eq a, Bounded a, Num a) => a -> a
    wrap a = if a == maxBound then 0 else a + 1

-- | Pipeline stages after the last read of a group until its beat can be
-- taken (see the module header): a group takes nIn / s + stages cycles.
stages :: forall s. KnownNat s => Int
stages = if natToNum @s == (1 :: Integer) then 4 else 5
