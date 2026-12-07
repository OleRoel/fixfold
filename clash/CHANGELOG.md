# Changelog of fixfold-blocks

## 0.1.1.0 (2026-12-07)

- `Blocks.Measure`: cycle counts of a generated network (latency, throughput) and of its nn_core
  (CYCLES over the bus) by simulation, which `fixfold generate` uses for CNNs.

## 0.1.0.0 (2026-12-07)

First release: valid/ready streams with register slices, a folded dense layer, CNN image
streams (padding, sliding windows, max pool), activations (ReLU, LeakyReLU, Sigmoid/Tanh
tables), weight ROMs, an Avalon-MM wrapper and simulation helpers.
