<!-- SPDX-FileCopyrightText: 2026 Ole Roel
     SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception -->
# fixfold formats

What fixfold defines and every target follows: the integer arithmetic, the network hash, the
golden files, the ROM files of a generated design, and the register map of its Avalon-MM
wrapper. A project that uses fixfold (a host program, a C reference, a test bench) can build on
this page; the code that implements each part is named in its section.

## 1. Numbers and arithmetic

Every value (input, weight, bias, activation) is a signed `B`-bit integer with `f` fractional
bits, Q(B-f).f; the default is `B = 16`, `f = 8` (Q8.8; `--frac F` changes f, `--bits B` changes
B, 2 <= B <= 16, 0 <= f <= B). The outputs of the network are 16 bit for every B (below). The
reference is `Gen.Quant` (`forwardNet`); the hardware (`clash/src/Blocks/Fixed.hs`, `Act.hs`,
`Window.hs`) and the C target (`c/fixfold_ops.h`) compute the same integers, bit for bit.
`fixfold check`, `golden`, `c` and `generate` take `--bits`.

`sat_B(v) = clamp(v, -2^(B-1), 2^(B-1) - 1)`, for B = 16 `clamp(v, -32768, 32767)`.

**Quantization** of a float `x` (weights and biases, at generation time):
`sat_B(floor(x * 2^f + 0.5))`. The inputs must be in the B-bit range (`check` and `golden` refuse
others).

**A dense layer or a convolution**, per output:

```
acc    = (bias << f) + sum_i x[i] * w[i]     exact (hardware: 48 bit, enough for 65,536
                                             inputs per output; C: int64)
result = sat_B(acc >> f)                     arithmetic shift: rounds towards minus infinity
result = activation(result)
```

The last dense layer or convolution of the network saturates with `sat_16` instead of `sat_B`, so
its outputs keep the range an argmax needs: with B = 8 the outputs of an MNIST network reach
40 in real terms, far outside Q4.4's [-8, 8). For B = 16 the two are the same.

The sum is exact, so its order does not matter. A convolution is the same per output pixel and
channel, over its k x k x C window; padding (even, `pads = [p, p, p, p]`) adds zeros. With G
groups (ONNX `group`), output channel o sums over the k x k x C/G window of its group's input
channels, `(o div (O/G)) * C/G` and on; G = C is a depthwise convolution.

**Activations** (on the result):

| ONNX | Integer function |
|---|---|
| none | `r` |
| `Relu` | `max(0, r)` |
| `LeakyRelu`, alpha = 2^-k (k = 1..15) | `r < 0 ? r >> k : r` |
| `Sigmoid`, `Tanh` | `table[i]`, see below |

Table activations: 1024 entries over the inputs [-8, 8) in steps of 1/64. Entry `i` is the
quantized value of the function at the middle of its interval, `g(-8 + (i + 1/2) / 64)`. The index
of a raw input `r`: `o = clamp(r + 8 * 2^f, 0, 16 * 2^f - 1)`, then `i = o >> (f - 6)` for
`f >= 6`, `i = o << (6 - f)` otherwise. The entries are quantized as weights are (with `sat_B`).
Every implementation uses these integers (the generator writes the table where a target needs
it), not its own `exp`.

**MaxPool**: kernel k x k, stride k, no padding; rows and columns that do not fill a window are
dropped (floor). **Argmax** (the class): the first index of the maximal output.

**Input order**: as ONNX's, flattened row-major. An image of several channels is channel-major:
all of channel 0, then channel 1, and so on.

## 2. Network hash

A 32-bit hash of the quantized network: equal hashes mean two programs read a model into the same
integers. Every golden file, generated design and generated C file carries it, and checks it
where it can.

FNV-1a (32 bit: offset basis 2166136261, prime 16777619) over a list of words; each word adds
its low 16 bits, low byte first. The words: the format, then per operator in graph order. The
format is `f` for B = 16 (so 16-bit hashes are those from before B existed), `0x8F00 + B, f`
otherwise; then

| Operator | Words |
|---|---|
| dense layer | nIn, nOut, act, weights (`[o][i]`, row-major), biases |
| convolution, no padding | 0x8C01, C, H, W, O, K, act, weights (`[o][c][i][j]`, ONNX order), biases |
| convolution, padding p > 0 | 0x8C02, C, H, W, O, K, p, act, weights, biases |
| grouped convolution, G > 1 groups | 0x8C03, C, H, W, O, K, p, G, act, weights (`[o][c][i][j]`, c < C/G), biases |
| max pooling | 0x8B01, C, H, W, K |

`act`: 0 none, 1 ReLU, 2 Sigmoid, 3 Tanh, 0x100 + k LeakyReLU with alpha 2^-k. C, H, W are the
operator's input channels and size (before padding), O the output channels, K the kernel side,
G the groups (ONNX `group`; G = C is a depthwise convolution). A convolution with G = 1 hashes as
before groups existed.
Implementation: `Gen.Quant.netHashOps`; `fixfold check`, `generate` and `c` print it.

## 3. Golden files

Text, one item per line; lines starting with `#` are comments.

```
# golden vectors of fixfold's reference model (raw Q8.8 integers)
frac 8
hash 0xcaf88a6b
inputs 784
outputs 10
lanes 0
cycles 0
vectors 23
in x1 x2 ... x784
out y1 y2 ... y10 argmax k
in ...
out ...
```

- Header: `frac`, `hash` (the network hash, hex), `inputs`, `outputs` are required. `bits` is
  B (section 1), written only when it is not 16, and 16 when missing. `vectors`, `lanes`, `cycles`
  are informational; a reader ignores header keys it does not know (a reader that knows no `bits`
  sees another hash than its own network's).
- Then per vector an `in` line (raw B-bit integers, input order of section 1) and an `out` line
  (raw 16-bit outputs and the argmax).
- `lanes` and `cycles` are 0 in a plain golden file. A golden file written next to an Avalon
  design (`generate --top nncore --golden FILE`) sets `cycles` to the CYCLES register the core
  reports per inference and `lanes` to the MACs of its widest layer (at most 255), so a host
  can check those too.
- Write one: `fixfold golden MODEL.onnx INPUTS --out FILE` takes the `in` lines of any
  golden file as inputs and computes the outputs with the reference model. Check a model against
  one: `fixfold check MODEL.onnx GOLDEN`. Both take `--frac F` and `--bits B`. Implementation:
  `Gen.Golden`.

## 4. ROM files of a generated design

`fixfold generate` writes, next to `Net.hs`, two files per layer with multipliers (dense layer
or convolution), `Net.layerK.weights` and `Net.layerK.biases` (K counts those layers from 0).
`Blocks.Rom.loadRom` reads them at Clash compile time (`loadRomB` with `--bits B`: B bits per value
in the ROM word).

- One ROM word per line, the values of the word as decimal integers separated by spaces, element
  0 first.
- Weights: the layer runs with `pe` outputs in parallel (`--pe`) and `s` inputs per output
  (`--simd`); `nf = nOut / pe` output groups. Word `g * (nIn / s) + c` holds
  `W[g*pe + k][c*s + j]` for k = 0..pe-1 (outer), j = 0..s-1 (inner): `pe * s` values.
- Biases: word `g` holds `b[g*pe + k]`, k = 0..pe-1.
- A convolution's weights are in the order its window arrives (`Blocks.Window`: one pixel of all
  channels per beat), not ONNX's `[o][c][i][j]`; the generator reorders them.
- A ROM of a single word gets a second line of zeros (Quartus rejects a one-word ROM as Clash
  writes it); it is never read.

The files are generated output, not an interface to keep stable between versions: regenerate
them with the design.

## 5. Avalon-MM wrapper (`--top nncore`)

`fixfold generate --top nncore` wraps the network in an Avalon-MM slave with double-buffered
inputs and outputs, for a host processor such as the HPS of an Intel/Altera SoC FPGA (`clash/src/Blocks/Avalon.hs`, top level `NNCore.hs`, entity `nn_core`).
32-bit data, word addresses (12 bit, a 16 KiB span), read latency 1, no waitrequest. Byte
offsets:

| Offset | Name | Access | Content |
|---|---|---|---|
| 0x0000 | ID | RO | 0x4E4E4334 ("NNC4") |
| 0x0004 | CTRL | WO | bit 0 START (ignored while busy), bit 1 OVERLAP (with START: accepted as soon as READY) |
| 0x0008 | STATUS | RO | bit 0 BUSY, bit 1 DONE, bit 2 BUF, bit 3 FILL, bit 4 READY |
| 0x000C | NET_HASH | RO | the network hash (section 2) |
| 0x0010 | N_INPUTS | RO | number of inputs |
| 0x0014 | N_OUTPUTS | RO | number of outputs |
| 0x0018 | FORMAT | RO | [7:0] f, [15:8] B (value width, 16 by default), [23:16] layers, [31:24] lanes |
| 0x001C | CYCLES | RO | cycles of the last completed inference |
| 0x0020 | ARGMAX0 | RO | argmax of output buffer 0 |
| 0x0024 | ARGMAX1 | RO | argmax of output buffer 1 |
| 0x0028 | DONE_COUNT | RO | completed inferences (wraps) |
| 0x002C | FEATURES | RO | bit 0: INPUT_PACKED4 is there (0 in cores before fixfold-blocks 0.1.6); bit 1: a gate network (section 6), the inputs are pixels 0..255, unsigned in every input register |
| 0x1000 + 4i | INPUT[i] | RW | input i of the FILL buffer, sign-extended (reads while idle only) |
| 0x2000 + 4o | OUTPUT0[o] | RO | output o of buffer 0, sign-extended |
| 0x2800 + 4o | OUTPUT1[o] | RO | output o of buffer 1, sign-extended |
| 0x3000 + 4k | INPUT_PACKED[k] | WO | INPUT[2k] = bits 15..0, INPUT[2k+1] = bits 31..16 |
| 0x3800 + 4k | INPUT_PACKED4[k] | WO | INPUT[4k+j] = bits 8j+7..8j (signed), j = 0..3; only if FEATURES bit 0 |

- At most 1024 inputs (the INPUT window); larger networks are rejected by the generator.
- With B < 16 (`--bits`) an input written (INPUT or a half of INPUT_PACKED) is saturated to B bits,
  and INPUT reads back the saturated value. The outputs are 16 bit for every B (section 1).
- INPUT_PACKED4 writes four inputs of 8 bits at once, so the bus keeps up with a network that takes
  four values per cycle. A core has it (FEATURES bit 0) if B <= 8 and its input beat has at least
  two values; for an image of several channels: at least two pixels per beat (`--in-beat`) and a
  number of pixels that is a multiple of four.
- Double buffering: inputs can be written into the FILL buffer at any time. START (while idle)
  runs the network on FILL, makes it BUF and toggles FILL. The results go to the output buffer
  BUF and stay there until the second START after it. So the host can write vector n+1 while
  vector n runs.
- Overlapping runs (a host that only writes CTRL = 1 need not know them): with CTRL = 3 a run
  starts while the one before still computes. STATUS.READY says that a START with OVERLAP is
  accepted: the inputs of the last run are read (FILL is free again) and at most one run is under
  way. At most two are, in different buffers; BUF is the one started last. An accepted START k + 2
  means that run k is finished; its outputs stay until those of run k + 2 arrive. CYCLES is the
  latency of the run finished last, DONE is set only while no run is under way.
- A run: write the inputs (INPUT or INPUT_PACKED), write CTRL = 1, wait until DONE_COUNT has
  grown (or STATUS.BUSY is low), read OUTPUT and ARGMAX of buffer STATUS.BUF.
- CYCLES counts from the cycle after START to the last output: the network's latency plus 3
  (`Blocks.Avalon.avalonOverhead`). The generated `NNCore.hs` states the value for its network,
  and a golden file written with it carries it (section 3).

## 6. Gate networks

A logic gate network computes with single bits: an 8-bit image becomes bit planes, convolutions made
of two-input gates follow, and one linear layer adds the weights of the bits that are set. No
multipliers. fixfold recognises such a model by the ONNX domain `fixfold.gates`; `check`, `golden`,
`c` and `generate` take it like any other (not `--stream`, `--qnet` and `--pe`).

**ONNX graph**, a chain:

| Node | Meaning |
|---|---|
| `GreaterOrEqual` (pixels `[N, 1, H, W]`, thresholds `[P, 1, 1]`), `Cast` to float | plane p is `pixel >= threshold p`; pixels and thresholds 0..255 |
| `fixfold.gates.LogicConv` (x, leaves, gates) | the gates (below) |
| `MaxPool` q x q, stride q, optional, only after a LogicConv | OR |
| `Flatten`, `Gemm` with transB = 1 | the linear layer |

`LogicConv`, attributes `kernel_shape = [K, K]` (K odd, zero padding K div 2, stride 1) and `depth` d
(1..6; the Clash target: 3): every output channel is one binary tree of gates.

- `leaves`, int64 `[O, 2^d]`: leaf j of kernel o reads bit `channel * K * K + row * K + column` of the
  patch.
- `gates`, uint64 `[O, 2^d - 1]`: the gates level by level, the leaves' level first; gate i of a level
  reads values 2i (a) and 2i + 1 (b) of the level before. Gate g (0..15) gives bit `2a + b` of g: 8 is
  AND, 14 OR, 6 XOR, 12 a itself, 0 and 15 the constants.

LogicConv is an ONNX function: the model carries its definition in standard operators, so ONNX
Runtime runs it (slowly) without knowing fixfold. `scripts/gates_onnx.py` builds such models
(`gate_model`); fixfold reads the node and its two tables, not the function's body.

**Arithmetic.** Weights and biases are B-bit values with f fractional bits (section 1). An output is
`sat_16(bias + sum of the weights whose bit is set)`, exact before the saturation, with f fractional
bits. Reference: `Gen.Gates`. In a golden file the `in` values are the pixels.

**Hash**, as section 2: the format, `0x8601`, H, W, P, thresholds; per convolution `0x8602`, C, H, W, O,
K, d, q (1 without pooling), leaves, gates; `0x8603`, inputs, outputs, weights (`[o][i]`), biases.

**C** (`Gen.GatesC`, `c/fixfold_gates.h`): every kernel is one expression of `& | ^ ~` on words that
hold one bit per image. `NAME_forward_batch` computes 64 images at once with plain `uint64_t`, more
with `-DFIXFOLD_GATES_BYTES=16`, `32` or `64` (GCC, Clang).

**Clash** (`Gen.GatesClash`, `Blocks.Gates`): a stream of `--in-beat` 1, 2 or 4 pixels per cycle (2
and 4: the first convolution needs 2 x 2 pooling, an image width they divide and a kernel of at most
3 x 3 or 5 x 5; its gates are there 2 or 4 times, those of the second convolution 2 times with 4).
With `--top nncore` the network is behind the register map of section 5. `--simd S` is the number
of bits per cycle in the linear layer (default: as many as it needs to keep up with the pixels).
`NAME.linear.weights` has one ROM word per cycle: positions of the last image in raster order, S
channels per word, output-major.
