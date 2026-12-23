# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
"""Logic gate networks as ONNX, in the form fixfold reads (docs/formats.md, "Gate networks").

    pixels [N, C, H, W] float 0..255
      -> GreaterOrEqual (thresholds [P, 1, 1]) -> Cast      P bit planes (C = 1)
      -> fixfold.gates.LogicConv -> MaxPool ...             bits as 0.0 / 1.0
      -> Flatten -> Gemm                                    one linear layer

LogicConv is an ONNX function: its body, made of standard operators, is stored in the model, so
ONNX Runtime runs it without knowing it. fixfold matches the name and generates gates.

LogicConv (x [N, C, H, W], leaves int64 [O, 2^depth], gates uint64 [O, 2^depth - 1]) -> [N, O, H, W]
  attribute depth, attribute kernel_shape [k, k] (k odd, zero padding k / 2, stride 1).
  Kernel o is a binary tree of two-input gates. Leaf j reads input leaves[o, j] =
  channel * k * k + row * k + column of the patch. gates[o] holds the gates level by level,
  the leaves' level first; gate g outputs bit 2 a + b of g (g = 8: AND, 14: OR, 6: XOR).

    gates_onnx.py models DIR          random test models g1 .. g4 with golden inputs (make gates-test)
    gates_onnx.py check MODEL GOLDEN  a golden file of fixfold against ONNX Runtime
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper

DOMAIN = "fixfold.gates"
OPSET = 18


def logic_conv_function(depth, k):
    """The body for one depth and kernel size (all LogicConv nodes of a model share it)."""
    leaves = 2 ** depth
    n = []

    def const(name, value, dtype=np.int64):
        n.append(h.make_node("Constant", [], [name], value=numpy_helper.from_array(np.array(value, dtype), name)))

    # the leaves as a convolution with one-hot kernels [O * 2^depth, C, k, k]
    const("one_i", [1]); const("two_i", [2]); const("kk", [k, k]); const("kk1", [k * k])
    const("flat", [-1]); const("onoff", [0.0, 1.0], np.float32); const("leaves_n", [leaves])
    const("two_u", 2, np.uint64)
    n += [
        h.make_node("Shape", ["x"], ["channels"], start=1, end=2),
        h.make_node("Shape", ["x"], ["batch"], start=0, end=1),
        h.make_node("Shape", ["x"], ["size"], start=2, end=4),
        h.make_node("Shape", ["leaves"], ["outs"], start=0, end=1),
        h.make_node("Mul", ["channels", "kk1"], ["inputs"]),
        h.make_node("Reshape", ["leaves", "flat"], ["leaf_list"]),
        h.make_node("OneHot", ["leaf_list", "inputs", "onoff"], ["one_hot"]),
        h.make_node("Concat", ["flat", "channels", "kk"], ["kernel_dims"], axis=0),
        h.make_node("Reshape", ["one_hot", "kernel_dims"], ["kernel"]),
        h.make_node("Conv", ["x", "kernel"], ["picked"], pads=[k // 2] * 4),
        h.make_node("Concat", ["batch", "outs", "leaves_n", "size"], ["tree_dims"], axis=0),
        h.make_node("Reshape", ["picked", "tree_dims"], ["picked5"]),
        h.make_node("Cast", ["picked5"], ["v0"], to=T.UINT64),
    ]
    first = 0
    for lv in range(depth):
        g = 2 ** (depth - 1 - lv)
        const(f"even{lv}", list(range(0, 2 * g, 2))); const(f"odd{lv}", list(range(1, 2 * g, 2)))
        const(f"from{lv}", [first]); const(f"to{lv}", [first + g]); const(f"gdims{lv}", [-1, g, 1, 1])
        first += g
        n += [
            h.make_node("Gather", [f"v{lv}", f"even{lv}"], [f"a{lv}"], axis=2),
            h.make_node("Gather", [f"v{lv}", f"odd{lv}"], [f"b{lv}"], axis=2),
            h.make_node("Mul", [f"a{lv}", "two_u"], [f"aa{lv}"]),
            h.make_node("Add", [f"aa{lv}", f"b{lv}"], [f"ix{lv}"]),
            h.make_node("Slice", ["gates", f"from{lv}", f"to{lv}", "one_i"], [f"g{lv}"]),
            h.make_node("Reshape", [f"g{lv}", f"gdims{lv}"], [f"gg{lv}"]),
            h.make_node("BitShift", [f"gg{lv}", f"ix{lv}"], [f"s{lv}"], direction="RIGHT"),
            h.make_node("Mod", [f"s{lv}", "two_u"], [f"v{lv + 1}"]),
        ]
    n += [h.make_node("Squeeze", [f"v{depth}", "two_i"], ["bits"]), h.make_node("Cast", ["bits"], ["y"], to=T.FLOAT)]
    return h.make_function(DOMAIN, "LogicConv", ["x", "leaves", "gates"], ["y"], n, [h.make_opsetid("", OPSET)],
                           attributes=["depth", "kernel_shape"])


def gate_model(size, thresholds, convs, weight, bias, k=3, meta=None, pools=None):
    """convs: [(leaves [O, 2^d], gates [O, 2^d - 1])], each followed by max pooling (pools: sizes, default 2,
    1: none); weight [O, features]."""
    depth = int(np.log2(np.asarray(convs[0][0]).shape[1]))
    inits, nodes = [], []

    def init(name, value, dtype):
        inits.append(numpy_helper.from_array(np.asarray(value, dtype), name))
        return name

    nodes.append(h.make_node("GreaterOrEqual", ["pixels", init("thresholds", np.reshape(thresholds, (-1, 1, 1)), np.float32)],
                             ["planes"], "threshold"))
    nodes.append(h.make_node("Cast", ["planes"], ["bits0"], "bits", to=T.FLOAT))
    for i, (leaves, gates) in enumerate(convs, 1):
        assert np.asarray(leaves).shape[1] == 2 ** depth and np.asarray(gates).shape[1] == 2 ** depth - 1
        nodes.append(h.make_node("LogicConv", [f"bits{i - 1}", init(f"leaves{i}", leaves, np.int64), init(f"gates{i}", gates, np.uint64)],
                                 [f"conv{i}"], f"conv{i}", domain=DOMAIN, depth=depth, kernel_shape=[k, k]))
        q = pools[i - 1] if pools else 2
        nodes.append(h.make_node("MaxPool", [f"conv{i}"], [f"bits{i}"], f"pool{i}", kernel_shape=[q, q], strides=[q, q]) if q > 1
                     else h.make_node("Identity", [f"conv{i}"], [f"bits{i}"], f"pool{i}"))
    nodes.append(h.make_node("Flatten", [f"bits{len(convs)}"], ["features"], "flatten", axis=1))
    nodes.append(h.make_node("Gemm", ["features", init("weight", weight, np.float32), init("bias", bias, np.float32)],
                             ["scores"], "linear", transB=1))
    graph = h.make_graph(nodes, "gates", [h.make_tensor_value_info("pixels", T.FLOAT, ["batch", 1, size, size])],
                         [h.make_tensor_value_info("scores", T.FLOAT, ["batch", np.asarray(weight).shape[0]])], inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", OPSET), h.make_opsetid(DOMAIN, 1)],
                         functions=[logic_conv_function(depth, k)], producer_name="fixfold gates_onnx.py", ir_version=9)
    for key, value in (meta or {}).items():
        model.metadata_props.add(key=key, value=str(value))
    return model


# name: (image size, thresholds, kernels per convolution, pooling per convolution, outputs, frac)
TESTS = {
    "g1": (16, [40, 128, 200], [8, 16], [2, 2], 10, 7),
    "g2": (13, [1, 255], [5, 12], [1, 2], 3, 5),        # odd size, no pooling first, features not a multiple of 64
    "g3": (12, [0, 90, 180, 220], [16, 8], [3, 1], 9, 2),  # a constant plane, 3 x 3 pooling, large weights
    "g4": (28, [96, 160], [6, 12, 16], [2, 2, 2], 11, 7),   # wide twice (4 -> 2 pixels per beat), then 7 x 7
}


def random_model(name, seed):
    size, th, kernels, pools, outs, frac = TESTS[name]
    rng = np.random.default_rng(seed)
    convs, c, s = [], len(th), size
    for o, q in zip(kernels, pools):
        convs.append((rng.integers(0, c * 9, (o, 8)), rng.integers(0, 16, (o, 7))))
        c, s = o, s // q
    w = rng.integers(-128, 128, (outs, c * s * s)) / 2 ** frac
    b = rng.integers(-128, 128, outs) / 2 ** frac
    return gate_model(size, th, convs, w, b, pools=pools), size


def main():
    args = sys.argv[1:]
    if args[:1] == ["models"] and len(args) == 2:
        out = Path(args[1])
        out.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(TESTS):
            m, size = random_model(name, i)
            onnx.checker.check_model(m, full_check=True)
            onnx.save(m, out / f"{name}.onnx")
            x = np.random.default_rng(100 + i).integers(0, 256, (20, size * size))
            x[0], x[1] = 0, 255
            (out / f"inputs_{name}.txt").write_text("frac 0\nhash 0x0\n" + "".join(
                f"in {' '.join(map(str, r))}\nout 0 argmax 0\n" for r in x))
    elif args[:1] == ["check"] and len(args) == 3:
        import onnxruntime as ort
        rows = [ln.split() for ln in Path(args[2]).read_text().splitlines()]
        frac = next(int(r[1]) for r in rows if r[0] == "frac")
        x = np.array([r[1:] for r in rows if r[0] == "in"], np.float32)
        want = np.array([r[1:-2] for r in rows if r[0] == "out"], np.int64)
        size = int(np.sqrt(x.shape[1]))
        y = ort.InferenceSession(args[1], providers=["CPUExecutionProvider"]).run(None, {"pixels": x.reshape(-1, 1, size, size)})[0]
        got = np.clip(np.rint(y.astype(np.float64) * 2 ** frac), -32768, 32767).astype(np.int64)
        ok = int((got == want).all(1).sum())
        print(f"{Path(args[1]).stem}: ONNX Runtime {ok}/{len(x)} vectors equal")
        sys.exit(ok != len(x) or not len(x))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
