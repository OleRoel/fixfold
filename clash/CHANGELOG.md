# Changelog of fixfold-blocks

## Unreleased

- `Blocks.Grouped`: a folded layer in which every output reads its own inputs of one beat
  through a constant gather table, for grouped and depthwise convolutions.
- `Blocks.Rom.vecRom`: a ROM of constants in logic (no block RAM); with one word the block
  multiplies by constants.

## 0.1.1.0 (2026-12-07)

- `Blocks.Measure`: cycle counts of a generated network (latency, throughput) and of its nn_core
  (CYCLES over the bus) by simulation, which `fixfold generate` uses for CNNs.

## 0.1.0.0 (2026-12-07)

First release: valid/ready streams with register slices, a folded dense layer, CNN image
streams (padding, sliding windows, max pool), activations (ReLU, LeakyReLU, Sigmoid/Tanh
tables), weight ROMs, an Avalon-MM wrapper and simulation helpers.
