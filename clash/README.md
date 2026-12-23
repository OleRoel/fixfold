# fixfold-blocks

**The Clash blocks that [fixfold](https://github.com/OleRoel/fixfold)'s generated hardware is
built from.**

fixfold compiles a float ONNX network to a fixed-point Clash streaming pipeline. It does not
write the hardware operators itself: it generates a small top level that wires the blocks of
this package together in graph order, one block per operator, each with its own folding factor
(how many multipliers it gets). The blocks also run as plain Haskell and compute exactly the
same integers as fixfold's reference model and its C target.

## Modules

| Module | What it holds |
|---|---|
| `Blocks.Domain` | The clock domain of the generated designs (100 MHz, synchronous reset) |
| `Blocks.Stream` | Valid/ready streams between blocks and register slices |
| `Blocks.Fixed` | Fixed-point arithmetic, bit-exact with the reference model and the C target |
| `Blocks.Act` | Activations (ReLU, LeakyReLU, Sigmoid/Tanh tables) and their stream block |
| `Blocks.Rom` | Weight and bias ROMs: synthesisable (block RAM, or constants in logic), or a plain list in tests |
| `Blocks.Dense` | The folded dense layer (ONNX Gemm) |
| `Blocks.Grouped` | A folded layer whose outputs read only some inputs of a beat (grouped and depthwise convolutions) |
| `Blocks.Gates` | Logic gate networks: bit planes, trees of two-input gates, a linear layer on bits |
| `Blocks.Window` | CNN image streams: padding, sliding windows, max pooling |
| `Blocks.Wide` | The same with several pixels per beat, for the first convolution and pooling |
| `Blocks.Avalon` | A network behind an Avalon-MM register map, for a host processor |
| `Blocks.Sim` | Simulation helpers for tests (not synthesisable) |
| `Blocks.Measure` | Cycle counts of a generated network by simulation (used by `fixfold generate`) |

## Use

Usually through fixfold, which generates the top level. The package is tested with GHC 9.10
and Clash 1.10.2. The test suite simulates every block, with and without stalls, against
fixfold's reference arithmetic:

```
cabal test fixfold-blocks
```

The design, the stream rules and the number formats are described in the fixfold repository:
`docs/design.md` and `docs/formats.md`.

## License

Apache-2.0 with the fixfold Output Exception (`LICENSE-EXCEPTION`): networks generated with
these blocks, and the hardware built from them, may be used under any terms.
