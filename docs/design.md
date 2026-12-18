<!-- SPDX-FileCopyrightText: 2026 Ole Roel
     SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception -->
# fixfold design

How fixfold turns an ONNX model into hardware and C, and why it is built this way. The formats
it defines (arithmetic, network hash, golden files, ROM files, register map) are in
[`formats.md`](formats.md).

## Overview

```
model.onnx ──> Onnx.Proto / Onnx.Model ──> Onnx.Chain ──> Gen.Quant ──┬─> Gen.Clash ──> Net.hs + ROM files ──> Clash ──> VHDL / Verilog
               protobuf decoder,           chain of       quantize,   │   (+ NNCore.hs: Avalon-MM wrapper)
               graph as a DAG              operators      reference   ├─> Gen.C ──> NAME.c, NAME.h, fixfold_ops.h
                                                          model, hash └─> Gen.Golden ──> golden files
```

- **Import** (`src/Onnx/`): a small protobuf decoder (no protoc), the graph as a DAG, then a
  chain of operators: dense layers (Gemm, MatMul + Add), Conv, MaxPool, activations, with the
  shape-only nodes (Flatten, Reshape, Identity, Dropout, a final Softmax) folded away. Anything
  else is refused with the node and the reason.
- **Quantization and reference model** (`src/Gen/Quant.hs`): weights and biases to Q(16-f).f,
  and `forwardNet`, the integer model every target must match bit for bit. This module defines
  the arithmetic; the hardware blocks and the C operators follow it.
- **Targets**: `Gen.Clash` (hardware), `Gen.C` (processors), `Gen.Golden` (test vectors). Both
  targets come from the same list of quantized operators.

## Decisions

**Quantization in the compiler.** fixfold reads a float model and quantizes it itself
(post-training, one Q format for the whole network), so any exported PyTorch model works
without a quantization-aware toolchain. QDQ / QLinear nodes are not read yet.

**Clash instead of HLS.** The generated design is an ordinary Haskell function: it can be
simulated cycle by cycle, tested, and compared with the reference model without a second model of
the hardware. Layer sizes, folding factors and beat widths are type-level numbers, so layers that
do not fit together are a compile error in the generated top level, not a simulation bug.

**A library of blocks and a small generated top level.** The blocks (`clash/src/Blocks/`) are
hand-written, parameterised Clash, each tested on its own. The generator only writes a short
`Net.hs` that chains them, plus ROM files with the weights. Generating all of the hardware as
text would make it large and hard to test, and a bug would have to be fixed in string
templates. The C target is built the same way: hand-written operators in `fixfold_ops.h`, a
generated file with the weights and one call per operator.

**Streams with valid/ready, not a fixed schedule.** Every connection is a stream:
`Signal dom (Maybe a)` forward (`Just` = valid) and `Signal dom Bool` ready backward; a beat
moves when it is valid and ready is high. As in AXI-Stream, valid and data never depend
combinationally on ready, and a valid beat stays unchanged until it is taken. Per-layer folding
gives every block its own rate and latency; with a fixed schedule the generator would have to
compute every cycle offset and redo it whenever a block's pipeline changes. With handshakes each
block can be written and tested alone, and blocks chain in any order. The cost is one ready
signal per block. The type has the shape of `clash-protocols`' `Df`, so a switch would be
mechanical.

**Weights in ROM files, not constant vectors.** Large constant `Vec`s make Clash's compile time
explode. The weights go into one ROM file per layer, loaded at compile time into a `MemBlob`,
which synthesis maps to block RAM.

## Hardware

### Folding

A fully parallel layer (one multiplier per weight) does not scale: 784 × 64 alone would be about
50,000 multipliers. Folding sets, per layer, how many multipliers it gets, trading throughput for
area:

- `--pe P`: outputs (neurons, or output channels of a convolution) computed in parallel. The
  layer runs `nf = nOut / P` groups of P outputs.
- `--simd S`: inputs per cycle for each of those outputs. The layer has `P * S` multipliers.
- `--in-beat N`: input values per beat of the network's input stream (an image: its channels,
  or two or four times that for several pixels per beat, see below).

### Dense layer (`Blocks.Dense`)

- The input vector is written into a double-buffered RAM, so the next vector loads while the
  current one is computed. Computing starts as soon as the input words it needs have arrived, so
  the first group runs right behind the input.
- Per group, the layer reads S inputs per cycle and multiplies them with P × S weights from its
  ROM. The pipeline has separate stages for the products, their sum (when S > 1), the
  accumulation (48 bit, exact) and rescale / saturate.
- Groups run back to back: the next group reads in the cycle after the previous group's last
  read, and finished beats wait in a short output queue sized so that a stalled consumer never
  overflows it.
- Cycles per vector: `max(nf * nIn / S, ni)` (ni = input beats). The latency is computed by
  stepping through this schedule (`Gen.Clash.latency`), and the golden test checks it against the
  simulation.

### Convolutions (`Blocks.Window`)

An image stream carries one pixel per beat (all channels), in raster order. A convolution is

```
[pad] |> slidingWindow |> dense |> activation |> [collect]
```

- `pad` puts a border of p zero pixels around the image without taking input beats.
- `slidingWindow` keeps the k-1 rows above the current one in a line buffer in block RAM (one
  word of (k-1)·c values per column) and the k × k window in registers, and emits one beat per
  output pixel with its k·k·c inputs.
- `dense` is the same folded dense block, applying the same weights to every window (the
  generator reorders the ONNX weights `[o][c][i][j]` to the window order). No new arithmetic,
  so the dense block's bit-exactness carries over.
- `collect` joins the nf groups of P channels into one output pixel.
- **Grouped and depthwise convolutions** (ONNX `group` > 1) use `Blocks.Grouped` instead of
  `dense`: each output reads only the k·k·C/G window inputs of its group, so a depthwise layer
  needs C times fewer multiplications than the same layer as an ordinary convolution with zero
  weights. Which window input each product takes is a constant table the generator writes into
  the module (wiring, a multiplexer per multiplier input over the reads); the weight and bias
  ROMs have the dense block's layout. `--pe` P outputs in parallel, `--simd` S of each output's
  k·k·C/G inputs per cycle: P·S multipliers, nf·(k·k·C/G)/S cycles per window. The window beat is
  held in a register while it is computed, and the next one is taken in the cycle of the last
  read. The pipeline after a read and the arithmetic are those of `dense`.
  A depthwise 3×3 followed by a 1×1 convolution is the separable form of a convolution whose
  kernels are combinations of a few fixed patterns (for example the low DCT frequencies).
  If all weights of a grouped layer are 0 or ±2^j (such fixed patterns: ones, gradients), the
  generator uses `groupedFixed` and writes the weights into the module as constant shift codes
  (no weight ROM file). A product is the input shifted and perhaps negated, computed in the
  cycle of its read together with the sum over S; only that sum is registered (`grouped`
  registers the selected inputs, the products and their sum). With `--simd` k·k·C/G (one read
  per window) the shifts are constant: wiring and adders. With more reads they are selected by
  the read (a small shifter per product), still without multipliers.
- `maxPool` keeps one row of partial maxima; rows and columns that do not fill a window are
  dropped (floor).
- **Used region:** the generator computes backwards which rows and columns each operator's
  successors actually use (pooling with floor drops some), and the window block computes only
  those. Nothing then runs after the network's last output, so the cycle count of an inference
  does not depend on when the next one starts, and the network is faster.
- A dense layer after the last image operator reads the stream's pixel-major order; the
  generator permutes its weight columns from ONNX's channel-major order.

**Several pixels per beat (`Blocks.Wide`).** With one pixel per beat an inference takes at least h·w
cycles, however many multipliers the layers have. `--in-beat` p·c with p = 2 or 4 reads p
neighbouring pixels per beat and builds the front of the network as

```
windowWide |> lanes (dense |> activation |> [collect]) |> maxPoolWide [|> narrow]
```

`windowWide` emits p windows per beat, `lanes` is p copies of the first convolution (p times its
multipliers and weight ROMs), and `maxPoolWide` takes the outputs of all copies at once and puts
out p / 2 pixels per beat, in every other row. For p = 4 `narrow` spreads them to one pixel per
beat through a queue of four beats. On average that is at most one pixel per cycle, so every later
block stays as it is. This needs a first convolution without padding, 2 × 2 max pooling behind it,
and p must divide both the image width and the output columns in use (then a beat always covers
whole halves of pooling cells); the generator rejects other networks. The results and the network
hash do not change, nor does the nn_core register map. Only the input limit goes: the later layers
need folds that keep up. On SiliconBrain's pruned digit network (28 × 28, folds 6,18,32,11 ×
9,9,S,T) the core alone on the DE25-Nano's Agilex 5:

| | latency | throughput | DSP blocks | ALMs | RAM blocks | setup slack at 100 MHz |
|---|---|---|---|---|---|---|
| one pixel, S 3, T 2 | 861 | 796 | 81 | 9,117 | 38 | 2.8 ns |
| two pixels, S 6, T 2 | 563 | 402 | 151 | 10,311 | 45 | 2.3 ns |
| two pixels, S 6, T 4 | 443 | 402 | 162 | 10,274 | 50 | 2.0 ns |

With four pixels per beat (S 9, T 4) the latency is 303 cycles and the throughput 232, but the
multipliers no longer fit that chip's 188 DSP blocks: Quartus has to build some of them in logic.

The line buffers grow with the row width, the registers do not: k·k·c values per window, so
wide images cost block RAM, not logic. (Until fixfold-blocks 0.1.2 the window was a shift
register of `(k-1)·w + k` pixels; on the 28 × 28 DCT network of SiliconBrain the line buffers
save about 930 ALMs and 3,600 registers of the core for 8 RAM blocks.)

### Activations (`Blocks.Act`)

ReLU and LeakyReLU (slope 2^-k, a shift) are a few gates. Sigmoid and Tanh are a 1024-entry
table per element of a beat (about 90 ALMs each on the Agilex 5); the generator writes the
tables into `Net.hs`.

### Cycle counts

For dense chains the generator computes latency and throughput. For CNNs it measures them: it
writes the design, simulates it (`Blocks.Measure` in fixfold-blocks; with `--top nncore` also
over the bus), then writes the files again with the measured values, which the generated module
exports and the golden tests check. To simulate, `generate` (`app/Measure.hs`) puts the
generated modules into a small cabal project in `~/.cache/fixfold/measure-*` and runs it with
`cabal run`, with fixfold-blocks from this checkout's `clash/` when it runs in one, from
`--blocks DIR`, or else from Hackage. The project stays, so a later run compiles only the
generated modules; `cabal.project.local` there takes settings of one's own (constraints,
repositories).

### Avalon-MM wrapper (`Blocks.Avalon`, `--top nncore`)

For a host processor: a register map with double-buffered inputs and outputs, an argmax, and a
cycle counter (`formats.md`, section 5). Inputs are kept in ONNX's order on the bus; for a
colour image the wrapper writes each value to the stream's pixel-major position. A run ends only
when the network has taken every input beat, so unused input pixels cannot leak into the next
run.

The blocks take a new vector while they still compute the one before, so the time per vector is
the throughput. A host gets it with overlapping runs (START with OVERLAP): the next run starts
when the inputs of the last one are read, with at most two runs under way, one per output buffer.
For the two-pixel network above that is a START every 403 cycles instead of every 446. It costs
about 120 ALMs and no DSP or RAM blocks.

## C target

- `fixfold_ops.h` holds the operators (`fixfold_dense`, `fixfold_conv2d`, `fixfold_maxpool`,
  the activations) as always-inlined C11 functions with the shapes as parameters. Since every
  call has constant shapes, the compiler specialises each one.
- The generated `NAME.c` holds the weights as `static const` arrays, the buffers, and
  `NAME_forward` with one call per operator; `NAME.h` is callable from C and C++. No heap, no
  library beyond the C standard headers.
- `fixfold_conv2d` copies the input into a zero-padded buffer, then applies each weight to a
  whole output row (`acc[x] += in[..][x + j] * w`). That inner loop vectorises, and was 1.5-3×
  faster on a PC than the six nested loops of the definition (on arm64, Debian's gcc vectorises it
  at `-O2` only for rows of a multiple of 8, otherwise at `-O3`). Unrolling with the weights as constants was measured and not adopted: slower
  with gcc, and the code grows with the number of weights.
- The accumulation is exact, so the loop order does not change any result. It is int32 where the
  generator proves it fits (per output `|bias << f| + sum |w| * 2^(B-1) < 2^31`, from the weights),
  else int64. On a PC int32 made the MNIST MLP 3.9× faster (6.3 → 1.6 µs) and the CNN 15 %
  (46 → 39 µs); it holds for every layer of the test models except the MNIST CNN's convolutions
  in Q8.8 and the MNIST MLP in Q4.12, which keep int64 (both in `make c-test`).
- `--bits B`: every operator saturates to B bits (`NAME_BITS`, a constant at each call), the last
  one with multipliers to 16. With B <= 8 the values are stored in `int8_t` (`NAME_value`, also
  the type of the input), else in `int16_t`; the outputs of the last layer with multipliers and
  everything after it in `int16_t`. The operators take the storage width as a constant
  argument. On a PC, 8-bit storage is not faster than 16 bits (gcc 52 against 39 µs for the CNN,
  clang 24 µs): it is for memory.
- **AVR** (avr-gcc): weights, biases and tables are `__flash` (`FIXFOLD_FLASH`), so `NAME.c` needs
  `-std=gnu11` (as the Arduino IDE builds `.c` files; the header says so with `#error` otherwise).
  `int` has 16 bits there: every `NAME.c` checks with `#if` that `int` and the largest object
  reach its largest array, so the 8-bit MNIST MLP (50,176 weights in one array) stops with a
  message. Convolutions sum each output in registers on AVR (`FIXFOLD_CONV_DIRECT`), and `NAME.c`
  raises itself to `-O3` there (`#pragma GCC optimize`): with the Arduino IDE's `-Os` the MNIST CNN
  takes 20.3 M cycles, with the pragma 5.2 M, for 2 KB more flash.
- The buffers and counters of `NAME.c` are `FIXFOLD_STATE` (`fixfold_ops.h`: `static` unless
  defined), so one call runs at a time. `-DFIXFOLD_STATE='static _Thread_local'` gives every
  thread its own (C11), and threads can run the network at the same time; the weights stay shared
  constants. `make c-test` checks that with 4 threads (`tests/c/threads.c`; with plain `static`
  the same test gets no vector right).
- `fixfold c` prints the memory a network takes: constants (flash on AVR), static buffers, and the
  caller's input and output.
- **Streaming** (`fixfold c --stream`): `NAME_row(row, out)` instead of `NAME_forward`, the image fed
  row by row (`[C][W]`; 1 after the last row, with the outputs). The same idea as the FPGA's
  windows: a convolution keeps a window of K rows (`fixfold_win_push`; padding rows are zero rows,
  border columns stay zero) and computes one output row on it with `fixfold_conv2d`; pooling keeps
  one output row (`fixfold_pool_row`); the first dense layer sums row by row (`fixfold_dense_row`,
  `fixfold_dense_fin`; the a32 bound covers every partial sum), the dense layers after it run on
  vectors. All convolutions share one output row. The MNIST CNN in Q4.4 needs 932 bytes instead
  of 6.9 KB (828 on AVR, without the row of sums of the vectorised order), and the caller one row
  of 28 bytes instead of the 784-byte image. The last input rows may only feed rows that pooling
  drops (MNIST: rows 26 and 27), so the outputs wait in `NAME_result` for the last row.
  `NAME_reset` forgets a partly fed image. Networks must start with a convolution or pooling and
  end in dense layers.
- `fixfold_ops.h` carries a hash of itself; every `NAME.c` checks it at compile time, so a
  network builds only with the operators it was generated for.

## Verification

Every target is checked against golden files, and every golden file against a model that does
not share fixfold's code:

| Check | What | Command |
|---|---|---|
| Blocks | each block under 7 stall patterns (random on both sides), the hold rule of the stream protocol, cycle budgets; against list references of the integer formulas | `make test` |
| Importer | the MLP rebuilt as other ONNX graphs (MatMul + Add, Flatten, Reshape, Constant, alpha/beta, Softmax) must import to the same hash; unsupported graphs must be refused | `make check-model` |
| Golden files | an independent numpy integer model (`scripts/test_models.py`) gives the same outputs bit for bit; onnxruntime in float gives the same argmax up to near ties | `make ref-check` |
| Hardware | the generated design, simulated cycle by cycle, with and without stalls, against the golden file; cycle counts as generated | `make golden` |
| Hardware over the bus | the Avalon wrapper with a host's bus sequence (packed and single writes, bus gaps, START while busy, overlapping runs) | `make golden-avalon` |
| C | the generated C, natively, from C++, and for aarch64 under QEMU; also with Debian's own gcc in fresh arm64 containers | `make c-test`, `make c-install-test` |
| C on AVR | the generated C on an ATmega2560 at 16 MHz in simavr (avr-gcc, `-Os`), against the golden files; streamed on an ATmega328P (Arduino Uno); cycles per inference, flash, RAM and stack (painted) | `make c-avr-test` |
| Uno camera example | `examples/uno_camera`: its image preparation on synthetic camera frames of the MNIST images (the network's result as on the original image); the sketch built with Debian's Arduino core as the IDE builds it, run in simavr with a simulated OV7670 + FIFO, its output equal to the PC's | `make uno-camera-test` |
| Pi webcam example | `examples/pi_webcam`: the same preparation on synthetic webcam frames (640×480, 320×240, padded rows), the network's result as on the original image; `pi_webcam -r` on a recorded frame; native and aarch64 under QEMU | `make pi-webcam-test` |
| Synthesis | Quartus alone: resources and timing at 100 MHz on the Agilex 5 | `make check-core` |

Test models: two trained MNIST networks (`tests/models/`) and models with random weights made by
`scripts/test_models.py` (colour input, padding, odd sizes, LeakyReLU, Sigmoid, Tanh).

## Results

MNIST MLP 784-64-10 (Q8.8), default fold (pe 64 and 10, one input per beat): 74 multipliers
(37 DSP blocks on the Agilex 5), 784 cycles per vector, latency 857 cycles (8.6 µs at 100 MHz),
about 4,400 ALMs for the design alone (`make check-core`).

MNIST CNN (conv 3×3 8, pool, conv 3×3 16, pool, dense 10; 5,258 parameters), latency in cycles
by `--simd` per layer:

| `--simd` | Multipliers | Latency | µs at 100 MHz |
|---|---|---|---|
| 1,1,1 | 34 | 8,812 | 88 |
| 3,4,1 | 98 | 2,586 | 26 |
| 9,8,1 | 210 | 1,220 | 12.2 |

With 9,8,1 the 784 input beats are the limit (98 DSP blocks, about 6,900 ALMs, 100 MHz met). On the board (SiliconBrain, DE25-Nano): 12.2 µs
per inference, 10,000 of 10,000 MNIST test images bit-exact against the C reference, timing met.

Generated C on a PC (gcc `-O2`, Q8.8): the MLP in about 1.6 µs, the MNIST CNN in about 39 µs per
inference.

Generated C on an AVR at 16 MHz (ATmega2560 in simavr, avr-gcc 14 `-Os`, `make c-avr-test`; all
bit-exact):

| Network | Format | ms per inference | Flash | RAM (static) |
|---|---|---|---|---|
| MNIST CNN | Q4.4 | 328 | 30.1 KB | 7.7 KB |
| c2 (3×15×15, conv 5×5 pad 2, conv 3×3) | Q4.4 | 207 | 23.9 KB | 3.6 KB |
| c2 | Q8.8 | 527 | 40.5 KB | 7.0 KB |
| l18 (3×18×18 colour CNN) | Q5.3 | 298 | 33.4 KB | 5.6 KB |
| c1 (3×16×16, conv 3×3 pad 1) | Q8.8 | 228 | 46.3 KB | 6.2 KB |

Streamed (`--stream`) on an ATmega328P (Arduino Uno: 32 KB of flash, 2 KB of RAM), 6 golden
vectors each:

| Network | Format | ms per inference | Flash | RAM (static + stack) |
|---|---|---|---|---|
| MNIST CNN | Q4.4 | 354 | 19.1 KB | 1,114 + 88 B |
| c2 | Q4.4 | 212 | 18.4 KB | 910 + 135 B |
| l18 | Q5.3 | 297 | 16.9 KB | 1,024 + 182 B |
| c1 | Q8.8 | 211 | 27.1 KB | 1,218 + 287 B |

Flash and RAM include the test program (stdio, a UART) and its golden vectors (the MNIST CNN's
23 input vectors are 18 KB of the ATmega2560's flash); the network alone is what `fixfold c`
prints (MNIST CNN in Q4.4: 5.5 KB of constants; 6.9 KB of buffers and 0.8 KB of input and
output, or streamed 0.9 KB and one row). About 27 cycles per MAC, most of it in the
convolutions; streaming costs 8 % (moving the windows).

**Choosing the Q format.** One format holds weights, biases, inputs and every layer's output, so
choose `f` by the range of the values before each activation, not by the weights: a value
saturates when it leaves ±2^(15-f). The MNIST weights stay below 1.7, but the logits reach
-31…35 (MLP) and -30…41 (CNN). `scripts/quant_compare.py` measures this on labelled data, with
accuracies from fixfold's reference model. Accuracy on the 10,000 MNIST test images (float:
97.57 % MLP, 98.81 % CNN):

| Format | Range | MLP | CNN |
|---|---|---|---|
| Q8.8 | ±128 | 97.58 % | 98.80 % |
| Q7.9 | ±64 | 97.57 % | 98.82 % |
| Q6.10 | ±32 | 97.57 % | 98.81 % |
| Q5.11 | ±16 | 97.45 % | 98.60 % |
| Q4.12 | ±8 | 86.62 % | 79.12 % |

At Q4.12 a fifth to a third of the logits saturate, and the outputs tie at the maximum for 25 %
(MLP) and 40 % (CNN) of the images. Q7.9 and Q6.10 lower the error per layer 3 to 5 times against
Q8.8 without saturating, but Q8.8 already agrees with the float argmax on 99.95 % of the images.

**Narrower values** (`--bits B`, in `fixfold check`, `golden`, `c` and `generate`). Q4.12's trouble
is the range of the logits, not that of the hidden values, so with B < 16 the last layer
saturates to 16 bits (docs/formats.md, section 1). Then 8 bits are enough for MNIST (reference
model on the 10,000 test images; inputs rounded to the format):

| Format | MLP | CNN |
|---|---|---|
| Q3.5 | 97.10 % | 98.32 % |
| Q4.4 | 97.46 % | 98.87 % |
| Q5.3 | 96.78 % | 98.45 % |

A third of the MLP's weights (a sixth of the CNN's) round to 0 in Q4.4. Saturating the last
layer to 8 bits as well would give 85.5 % (MLP) and 79.3 % (CNN): the logits tie at 7.94.

## Limits and next steps

- Graphs must be chains: no branches, no residual Add, no concatenation.
- Conv: square kernel, stride 1, same padding on all sides, no dilation (groups: any G that
  divides C and O). MaxPool: kernel = stride, no padding.
- One Q format for the whole network; post-training quantization only. Values narrower than
  16 bits (`--bits`) everywhere; network.qnet (`--qnet`, SiliconBrain's host tools) holds 16-bit
  networks only.
- The C target's streaming mode needs convolutions or pooling first and dense layers at the end;
  a dense network (an MLP) has no rows to stream, and its weights are the larger part anyway.
- The Avalon wrapper takes at most 1024 inputs (a wider register map would be an interface
  change); the C target has no such limit.
- Likely next: BatchNorm folded into Conv at export, stride 2 and residual Add when a model needs
  them, QDQ import, Sigmoid / Tanh tables in block RAM.
