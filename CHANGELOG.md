# Changelog of fixfold

## 0.1.1.0 (2026-12-07)

- `generate` measures a CNN's cycle counts without a checkout of the repository: it builds a
  small cabal project with the generated modules in `~/.cache/fixfold`, with fixfold-blocks from
  Hackage (>= 0.1.1), from `--blocks DIR` (new), or from `./clash` in a checkout. The
  repository's `make measure` and `make measure-avalon` are gone.
- Measuring no longer needs `--name Net`.

## 0.1.0.0 (2026-12-07)

First release.

- ONNX reader for small networks (MLPs, small CNNs), quantized to fixed point (Q8.8 by
  default). Operators: Gemm, MatMul, Add (as bias), Relu, LeakyRelu (alpha 2^-k), Sigmoid,
  Tanh, Conv (with padding), MaxPool, Flatten, Reshape, Identity, Dropout; see the README's
  "Scope and limits".
- Two targets from one integer model: a Clash streaming pipeline built from the blocks of
  fixfold-blocks, and a dependency-free C11 file. Both are bit-exact with the generator's
  reference model.
- Known limitation: measuring a CNN's cycle counts (`generate` without `--cycles`) needs a
  checkout of the repository; the Hackage packages do not include its Makefile and measurement
  harness. Installed from Hackage, give the counts with `--cycles L,T[,C]`.
