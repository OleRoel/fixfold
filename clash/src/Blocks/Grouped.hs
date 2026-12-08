-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoImplicitPrelude #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Normalise #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.KnownNat.Solver #-}
{-# OPTIONS_GHC -fplugin GHC.TypeLits.Extra.Solver #-}

-- | A folded layer in which every output reads only some inputs of one beat:
-- the window of a grouped or depthwise convolution (ONNX Conv with group > 1),
-- where output channel o sees only the input channels of its group. 'Blocks.Dense'
-- would multiply every output with every input of the window, most of them by
-- zero; here each output reads its own @t * s@ inputs.
--
-- Type parameters (all known at generation time):
--
-- * @f@, @bi@, @bo@: as 'Blocks.Dense.denseB' (fractional bits, input / weight
--   width, output width);
-- * @n@: values per input beat (a window: k * k * c);
-- * @nf@, @pe@: @pe@ outputs in parallel, in @nf@ groups; each group leaves as
--   one beat of @pe@ values (nOut = nf * pe);
-- * @t@, @s@: every output sums t * s products, @s@ per cycle in @t@ reads.
--
-- pe * s multipliers in all. Which input a product takes is a constant table
-- (the gather table, @Vec (nf * t) (Vec (pe * s) (Index n))@): word @g * t + r@
-- holds, for read r of group g, the input index of lane j of output k at
-- position @k * s + j@ (k-major, as the weights). The generator writes it; it is
-- wiring (a multiplexer per lane over the reads), not memory.
--
-- Output @g * pe + k@ of a beat x:
--
-- > acc = (b[g*pe+k] << f) + sum over r, j of W[g*t+r][k*s+j] * x[table[g*t+r][k*s+j]]
-- > y   = saturate_bo (acc >> f)
--
-- the arithmetic of 'Blocks.Fixed' (docs/formats.md), so the outputs are
-- bit-exact with the reference model whatever the order of the sum.
--
-- Schedule: the block holds the beat it computes in a register. Per cycle one
-- read: the table word of read (g, r) selects the pe * s inputs, and the weight
-- ROM is read at the same address; the products follow one cycle later, when the
-- ROM data arrives. The groups follow each other without a gap, and the next
-- beat is taken in the cycle of the last read of the current one, so a beat
-- takes @nf * t@ cycles. The pipeline after a read and the output queue are
-- those of 'Blocks.Dense' (@stages@: 4 for s = 1, else 5; 'Depth' with t reads
-- per group).
--
-- Weight ROM: nf * t words of pe * s values, word @g * t + r@ holds
-- @W[g*t+r][k*s+j]@ (k-major). Bias ROM: nf words, word g holds @b[g*pe + k]@.
module Blocks.Grouped (grouped, groupedB, GDepth) where

import Clash.Prelude

import Blocks.Fixed (Acc, Value, addProd, biasAcc, mulProd, rescale)
import Blocks.Rom (Rom)
import Blocks.Stream (Block)

-- | Entries of the output queue: 1 + ceil (5 / t), t reads per group (as
-- 'Blocks.Dense.Depth').
type GDepth t = 1 + Div (4 + t) t

data St bi bo n nf pe t s d = St
  { sCur  :: Maybe (Vec n (Signed bi))     -- ^ the beat being computed
  , sG    :: Index nf                      -- ^ group being read
  , sR    :: Index t                       -- ^ read within the group
  , sW    :: Index (nf * t)                -- ^ weight ROM and table address: g * t + r
  , sInfl :: Index (d + 1)                 -- ^ groups started and not yet taken
  , sPend :: Maybe (Vec pe (Vec s (Signed bi)), Bool, Bool)
    -- ^ read issued last cycle: the selected inputs per output, first and last read of the group
  , sMul  :: Maybe (Vec pe (Vec s (Signed (bi + bi))), Maybe (Vec pe (Signed bi)), Bool)
  , sProd :: Maybe (Vec pe (Signed (bi + bi + s - 1)), Maybe (Vec pe (Signed bi)), Bool)
  , sAcc  :: Vec pe Acc
  , sFin  :: Maybe (Vec pe Acc)
  , sQ    :: Vec d (Vec pe (Signed bo))     -- ^ output queue, head first
  , sQn   :: Index (d + 1)
  }
  deriving (Generic, NFDataX)

-- | The 16-bit layer (Q(16-f).f): 'groupedB' with bi = bo = 16.
grouped
  :: forall f n nf pe t s dom.
     ( HiddenClockResetEnable dom
     , KnownNat f, KnownNat n, KnownNat nf, KnownNat pe, KnownNat t, KnownNat s
     , 1 <= n, 1 <= nf, 1 <= pe, 1 <= t, 1 <= s
     , KnownNat (GDepth t), 1 <= GDepth t )
  => Vec (nf * t) (Vec (pe * s) (Index n))  -- ^ gather table
  -> Rom dom (nf * t) (Vec (pe * s) Value)    -- ^ weights
  -> Rom dom nf (Vec pe Value)                -- ^ biases
  -> Block dom (Vec n Value) (Vec pe Value)
grouped = groupedB @f @16 @16 @n @nf @pe @t @s

-- | The layer with bi-bit inputs, weights and biases and bo-bit outputs.
groupedB
  :: forall f bi bo n nf pe t s dom.
     ( HiddenClockResetEnable dom
     , KnownNat f, KnownNat bi, KnownNat bo, KnownNat n, KnownNat nf, KnownNat pe, KnownNat t, KnownNat s
     , 1 <= bi, 1 <= bo, 1 <= n, 1 <= nf, 1 <= pe, 1 <= t, 1 <= s
     , KnownNat (GDepth t), 1 <= GDepth t )
  => Vec (nf * t) (Vec (pe * s) (Index n))
  -> Rom dom (nf * t) (Vec (pe * s) (Signed bi))
  -> Rom dom nf (Vec pe (Signed bi))
  -> Block dom (Vec n (Signed bi)) (Vec pe (Signed bo))
groupedB table wRom bRom (inp, rdy) = (out, rdyUp)
  where
    (out, rdyUp, wA, bA) = unbundle (mealy step s0 (bundle (inp, rdy, wRom wA, bRom bA)))

    s0 :: St bi bo n nf pe t s (GDepth t)
    s0 = St Nothing 0 0 0 0 Nothing Nothing Nothing (repeat 0) Nothing (repeat (repeat 0)) 0

    depth = natToNum @(GDepth t) :: Index (GDepth t + 1)

    step s (i, r, ws, bs) = (s', (outBeat, up, sW s, sG s))
      where
        outBeat = if sQn s == 0 then Nothing else Just (sQ s !! (0 :: Index (GDepth t)))

        -- t: one read per cycle on the held beat
        firstR = sR s == 0
        lastR = sR s == maxBound
        lastBeat = lastR && sG s == maxBound
        issue = case sCur s of
          Just _ -> not firstR || sInfl s < depth
          Nothing -> False
        -- the next beat is taken when none is held, or in the cycle of the last read
        up = case sCur s of
          Nothing -> True
          Just _ -> issue && lastBeat
        gathered = case sCur s of
          Just x -> unconcat (SNat @s) (map (x !!) (table !! sW s))
          Nothing -> repeat (repeat 0)

        -- t+1: the weights of last cycle's read arrive -> products
        mul' = case sPend s of
          Nothing -> Nothing
          Just (xs, firstG, lastG) ->
            Just (zipWith (zipWith mulProd) xs (unconcat (SNat @s) ws), if firstG then Just bs else Nothing, lastG)

        -- t+2: sum over the s products (s = 1: straight from the products, no register)
        sumIn = if natToNum @s == (1 :: Integer) then mul' else sMul s
        prod' = (\(ps, b, l) -> (map (sum . map resize) ps :: Vec pe (Signed (bi + bi + s - 1)), b, l)) <$> sumIn

        -- t+3: accumulate; after the group's last read the result goes to sFin
        (acc', fin') = case sProd s of
          Nothing -> (sAcc s, Nothing)
          Just (ps, start, lastG) ->
            let a = zipWith addProd (maybe (sAcc s) (map (biasAcc @f)) start) ps
             in (a, if lastG then Just a else Nothing)

        -- t+4: rescale -> the output queue
        done = map (rescale @f @bo) <$> sFin s
        taken = sQn s /= 0 && r
        (q1, n1) = if taken then (sQ s <<+ repeat 0, sQn s - 1) else (sQ s, sQn s)
        (q2, n2) = case done of
          Nothing -> (q1, n1)
          Just v -> (replace n1 v q1, n1 + 1)

        infl' = sInfl s + (if issue && firstR then 1 else 0) - (if taken then 1 else 0)

        cur' = case i of
          Just v | up -> Just v
          _ | issue && lastBeat -> Nothing
            | otherwise -> sCur s

        s1 = s { sCur = cur'
               , sPend = if issue then Just (gathered, firstR, lastR) else Nothing
               , sMul = mul', sProd = prod', sAcc = acc', sFin = fin'
               , sQ = q2, sQn = n2, sInfl = infl' }

        s' | not issue = s1
           | lastBeat = s1 { sW = 0, sR = 0, sG = 0 }
           | lastR = s1 { sW = sW s + 1, sR = 0, sG = sG s + 1 }
           | otherwise = s1 { sW = sW s + 1, sR = sR s + 1 }
