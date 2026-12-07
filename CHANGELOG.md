# Changelog of fixfold

## 0.1.0.0 (2026-12-07)

First release.

- ONNX reader for small networks (MLPs, small CNNs), quantized to fixed point (Q8.8 by
  default). Operators: Gemm, MatMul, Add (as bias), Relu, LeakyRelu (alpha 2^-k), Sigmoid,
  Tanh, Conv (with padding), MaxPool, Flatten, Reshape, Identity, Dropout; see the README's
  "Scope and limits".
- Two targets from one integer model: a Clash streaming pipeline built from the blocks of
  fixfold-blocks, and a dependency-free C11 file. Both are bit-exact with the generator's
  reference model.
