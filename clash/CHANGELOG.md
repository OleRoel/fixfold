# Changelog of fixfold-blocks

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
