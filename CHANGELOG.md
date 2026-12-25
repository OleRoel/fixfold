# Changelog of fixfold

## Unreleased

Breaking change of the library: `Gen.Clash.Opts` has a new field `oShift`; code that builds it
positionally needs it. The command line only gains options.

- Logic gate networks (docs/formats.md, section 6): models with the ONNX function
  `fixfold.gates.LogicConv` (scripts/gates_onnx.py), bit planes, gate convolutions and one linear
  layer. `check`, `golden`, `c` (bit-sliced, `NAME_forward_batch`) and `generate` (a streaming
  pipeline without multipliers, `--in-beat` 1, 2 or 4 pixels, also `--top nncore`; needs `Blocks.Gates`
  of the next fixfold-blocks). Tested by
  `make gates-test`. The hashes and the generated code of other networks are unchanged.
- The importer reads uint64 tensors.
- `generate --shift-add [N]`: shifts and adders instead of multipliers, for networks whose weights are
  all 0, +-2^j or a sum of two such terms (others are rejected). Same outputs, cycles and register map;
  layers with at most N weight words (default 4) have them as constants in the logic. Needs
  `Blocks.Dense.denseShiftB` of the next fixfold-blocks. Without the option the generated code is unchanged.
  Tested by `make shift-test`.

## 0.4.0.0 (2026-12-19)

Breaking change of the library (hence 0.4): `Gen.Qnet.renderQnet` takes the format (`Fmt`) instead
of the number of fractional bits. The command line, the hashes and the generated code of existing
networks are unchanged.

- The generated nn_core can overlap runs (`Blocks.Avalon` of fixfold-blocks 0.1.5;
  docs/formats.md, section 5): a host that writes CTRL = 3 gets the network's throughput instead of
  its latency per vector. `make golden-avalon` tests it.
- Cores of at most 8 bits (`--bits 8`) take four inputs per bus word if their input beat has at
  least two values (INPUT_PACKED4, FEATURES; needs fixfold-blocks 0.1.6, docs/formats.md, section 5).
- `generate --qnet` also for `--bits` < 16 (network.qnet version 6, with a line `bits B`).

## 0.3.0.0 (2026-12-18)

Breaking change of the library (hence 0.3): `Gen.Clash.Stage` has a new constructor `SWide`; code
that matches on all constructors needs the new case. The command line only gains values of
`--in-beat`; the hashes and the generated code of networks without them are unchanged.

- `fixfold generate --in-beat` p · channels with p = 2 or 4: p pixels per beat for a network that
  starts with a convolution without padding followed by 2 × 2 max pooling (p divides the image
  width and the output columns in use), with the first convolution's multipliers p times. Lifts the
  limit of one cycle per input pixel. Same outputs and hash; needs `Blocks.Wide` of
  fixfold-blocks 0.1.4. Tested by `make wide-test`.
- `generate` outside a checkout measures with fixfold-blocks >= 0.1.4 (the version with
  `Blocks.Wide`).
- The library exports `Gen.Clash.macLanes` and `isPool`.

## 0.2.1.0 (2026-12-16)

No change to the library API, the command line or the hashes of networks; fixfold-blocks is
unchanged (still >= 0.1.2 && < 0.2).

- C target: the buffers and counters of the generated `NAME.c` are declared `FIXFOLD_STATE`
  (`static` unless defined). Built with `-DFIXFOLD_STATE='static _Thread_local'`, every thread
  has its own, so several threads can run the network at the same time (e.g. the windows of an
  image with OpenMP). `make c-test` runs every model on 4 threads at once (`tests/c/threads.c`).
  The generated code is otherwise unchanged; `fixfold_ops.h` has a new hash.

## 0.2.0.0 (2026-12-08)

Breaking change of the library (hence 0.2): the exported records `Onnx.Chain.Conv` and
`Gen.Quant.QConv` have a new field for the groups (`cG`, `qcG`), and `Gen.Clash.Stage` has a new
constructor `SGConv`; code that builds or matches them positionally needs the new field. The
command line and the hashes of networks without groups are unchanged; network.qnet is now
version 5, and `fixfold_conv2d` takes the groups, so generated C files and `fixfold_ops.h` must
come from the same fixfold (as before, a hash check says so).

- Grouped and depthwise convolutions (ONNX Conv with `group` > 1, any G that divides the input
  and output channels): reference model, hash (a new word 0x8C03, docs/formats.md; networks
  without groups keep their hashes), network.qnet version 5, the C target (`fixfold_conv2d`
  takes the groups) and the hardware (`Blocks.Grouped` of fixfold-blocks, each output reads only
  its group's inputs). Tested with three new test models (`make group-test`).
- A grouped layer whose weights are all 0 or ±2^j (a fixed basis, e.g. DCT kernels as depthwise
  3×3 + 1×1) becomes `Blocks.Grouped.groupedFixed` with the weights as constant shift codes in
  the module: no multipliers and no weight ROM, and fewer registers than `grouped`.
- `generate` outside a checkout measures with fixfold-blocks >= 0.1.2 (the version with
  `Blocks.Grouped`).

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
