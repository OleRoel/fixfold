# Test models

The trained networks the tests use by default. Everything else (models with random weights, the
operator variants) is made by `scripts/test_models.py` into `build/models`; see the Makefile.

| File | What | Network hash |
|---|---|---|
| `mnist_mlp.onnx` | MLP 784-64-10, ReLU, trained on MNIST (float, PyTorch 2.15 export) | `0xcaf88a6b` (Q8.8) |
| `mnist_cnn.onnx` | CNN: conv 3x3 8, ReLU, pool 2, conv 3x3 16, ReLU, pool 2, dense 400-10; trained on MNIST | `0x99f60646` (Q8.8) |
| `mnist_golden.txt` | 23 input vectors (MNIST test images) and the MLP's outputs, raw Q8.8 | |

- Inputs: `x = pixel / 252.45 + 0.01` (pixel 0..255, row-major 28x28), as the models' metadata
  says; raw Q8.8 in the golden file.
- The golden file's outputs come from fixfold's reference model (`fixfold golden`). They
  were also identical to those of SiliconBrain's own, independent reference when the file was
  made (2026-12-01), and `make ref-check` compares them with the numpy integer model of
  `scripts/test_models.py` on every run. The CNN's golden file is computed from the same inputs
  into `build/cnn_golden.txt` and checked the same way.
- Both models were trained in SiliconBrain, the project that runs them on the DE25-Nano (the CNN
  with `--simd 9,8,1`: 12.2 µs per inference, 10,000 of 10,000 MNIST test images bit-exact).

## Licences

- The models: Apache-2.0 with the fixfold Output Exception, as the rest of fixfold.
- `mnist_golden.txt` holds pixels of 23 images of the MNIST test set (Yann LeCun, Corinna Cortes,
  Christopher J. C. Burges), which is distributed under the Creative Commons
  Attribution-ShareAlike 3.0 licence (CC BY-SA 3.0); the file is under that licence too.
