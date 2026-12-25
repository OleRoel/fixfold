# Changelog of fixfold-blocks

## Unreleased

- `Blocks.Gates`: logic gate networks: bit planes (`planes`), trees of two-input gates (`kernels`), and
  a linear layer on bits without multipliers (`bitLinear`).
- `Blocks.Wide.padWide`: zero padding on a stream of several pixels per beat.
- `Blocks.Avalon.nnCoreAvalonPixels`: the register map for networks whose inputs are pixels, 0..255
  (FEATURES bit 1).
- `Blocks.Dense.denseShiftB`: the dense layer for weights that are sums of at most two terms 0 or +-2^j,
  given as shift codes (`Blocks.Fixed.shift2`, `sumShift2`): no multipliers, the schedule of `denseB`.
- `Blocks.Dense`, `Blocks.Grouped`: accumulators as wide as the layer needs (`Blocks.Fixed.AccOf`) instead
  of 48 bits; the outputs are unchanged. `saturate`, `rescale`, `biasAcc`, `addProd` and `mulAcc` take any
  accumulator width.
- `Blocks.Measure`: networks with inputs of any numeric type, not only `Signed` (the first type parameter of
  `netCycles` and `netCyclesReport` is now that type instead of the width).

## 0.1.6.0 (2026-12-19)

- `Blocks.Avalon`: INPUT_PACKED4 (0x3800), four inputs of 8 bits per bus word, for networks with
  inputs of at most 8 bits and at least two values per beat; the new register FEATURES (0x002C) tells
  hosts whether a core has it. Everything else is unchanged.

## 0.1.5.0 (2026-12-18)

- `Blocks.Avalon`: overlapping runs. START with the new bit OVERLAP (CTRL bit 1) is accepted as soon
  as the inputs of the run before are read (new STATUS bit 4, READY); two runs can be under way.
  Hosts that write CTRL = 1 see no difference, except that ARGMAX may change just before DONE.

## 0.1.4.0 (2026-12-18)

- `Blocks.Wide`: image streams with several pixels per beat (`windowWide`, `lanes`, `maxPoolWide`,
  `narrow`) for the first convolution and pooling of a CNN.
- `Blocks.Avalon`: the input RAM's layout for images of several channels with several pixels per beat.

## 0.1.3.0 (2026-12-15)

- `Blocks.Window.slidingWindow` / `slidingWindowCrop`: the rows above the current one in a line
  buffer in block RAM (w words of (k-1)·c values) instead of a shift register of
  ((k-1)·w + k)·c values; registers: the k × k window. Same outputs and timing.

## 0.1.2.0 (2026-12-08)

- `Blocks.Grouped`: a folded layer in which every output reads its own inputs of one beat
  through a constant gather table, for grouped and depthwise convolutions.
- `Blocks.Grouped.groupedFixed`: the same layer for weights 0 or ±2^j, given as constant shift
  codes (`Pow2`, `pow2Code`): shifts instead of multipliers, and the products are summed in the
  cycle of their read, without the input and product registers of `grouped`.
- `Blocks.Rom.vecRom`: a ROM of constants in logic (no block RAM); with one word the block
  multiplies by constants.

## 0.1.1.0 (2026-12-07)

- `Blocks.Measure`: cycle counts of a generated network (latency, throughput) and of its nn_core
  (CYCLES over the bus) by simulation, which `fixfold generate` uses for CNNs.

## 0.1.0.0 (2026-12-07)

First release: valid/ready streams with register slices, a folded dense layer, CNN image
streams (padding, sliding windows, max pool), activations (ReLU, LeakyReLU, Sigmoid/Tanh
tables), weight ROMs, an Avalon-MM wrapper and simulation helpers.
