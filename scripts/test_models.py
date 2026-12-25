# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
"""Test models for fixfold and an independent integer reference (numpy).

Run in this repository's Python environment (pyproject.toml: torch, onnx, onnxruntime):

  uv run python scripts/test_models.py models OUTDIR
      random-weight models and their input vectors: c1, c2, c1_same, l18, l32 (colour input,
      Conv padding), leaky3, sigmoid, tanh (784-64-10 MLPs), sigout (a sigmoid on the outputs),
      dw, gc, dct (grouped and depthwise convolutions), gp (as gc, on an even size),
      gq (as gp, of the first convolution only 8 x 8 outputs are used),
      sa (weights that are sums of two powers of two, for generate --shift-add);
      OUTDIR/NAME.onnx and
      OUTDIR/inputs_NAME.txt
  uv run python scripts/test_models.py variants MLP.onnx GOLDEN OUTDIR
      the 784-64-10 MLP rebuilt as other ONNX graphs: ok_*.onnx must import to the same network
      (checked here with onnxruntime on GOLDEN's inputs), bad_*.onnx must be rejected
  uv run python scripts/test_models.py check MODEL.onnx GOLDEN
      compare GOLDEN (from fixfold golden) with the numpy integer model below (bit-exact)
      and with onnxruntime in float (argmax, largest difference); the format (frac, bits)
      from GOLDEN's header
  uv run python scripts/test_models.py narrow INPUTS OUT BITS FRAC
      INPUTS' vectors in the format Q(BITS-FRAC).FRAC (rounded, saturated), for golden files of
      a narrower format

The trained MNIST models are not made here: tests/models/ (see its README.md).
"""
import math, sys, os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F = 8   # fractional bits; check() takes them, and B, from the golden file
B = 16  # value bits; the last layer with multipliers saturates to 16 bits

# ---- random-weight models (torch) ----

def models():
    import torch.nn as nn

    def c1():
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(4, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(8 * 4 * 4, 10)), (3, 16, 16)

    def c2():
        # odd sizes: the floor of both poolings drops a row and a column (crop),
        # 5x5 kernel with padding 2
        return nn.Sequential(nn.Conv2d(3, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(6, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(8 * 3 * 3, 5)), (3, 15, 15)

    def colour_cnn(side):
        # a small colour CNN: 3xSxS -> c8 k3 p1 -> pool -> c16 k3 p1 -> pool -> dense 3
        # (l32 has 3072 inputs, beyond the nn_core register map)
        return lambda: (nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Flatten(), nn.Linear(16 * (side // 4) ** 2, 3)),
                        (3, side, side))

    def mlp(act):
        # 784-64-10 with one hidden activation (LeakyReLU slope 2^-3, Sigmoid / Tanh by table)
        return lambda: (nn.Sequential(nn.Linear(784, 64), act, nn.Linear(64, 10)), (784,))

    def sigout():
        # a table activation on the output layer (with --bits B < 16 its input is 16 bit)
        return nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10), nn.Sigmoid()), (784,)

    def dw():
        # depthwise 3x3 with channel multiplier 2 and padding, then a 1x1 convolution
        return nn.Sequential(nn.Conv2d(3, 6, 3, padding=1, groups=3), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(6, 8, 1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(8 * 4 * 4, 10)), (3, 16, 16)

    def gc():
        # a grouped convolution (2 groups of 3 input channels, no padding) first, on odd sizes:
        # the floor of the pooling crops it (6x13x13: 1014 inputs, within nn_core's 1024)
        return nn.Sequential(nn.Conv2d(6, 4, 3, groups=2), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(4, 8, 3, padding=1, groups=4), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(8 * 2 * 2, 5)), (6, 13, 13)

    def dct():
        # the MNIST CNN with its second convolution split as SiliconBrain's DCT kernels:
        # depthwise 3x3 (3 basis responses per channel, linear), then 1x1 to 16 channels.
        # The depthwise weights are the integer basis (ones, x and y gradient: 0, +-1), so
        # generate fixes them in the logic (Blocks.Rom.vecRom)
        import torch
        m = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(8, 24, 3, groups=8), nn.Conv2d(24, 16, 1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(16 * 5 * 5, 10))
        g = torch.tensor([-1.0, 0.0, 1.0])
        basis = torch.stack([torch.ones(3, 3), g.repeat(3, 1), g[:, None].repeat(1, 3)])
        with torch.no_grad():
            m[3].weight.copy_(basis.repeat(8, 1, 1).unsqueeze(1))
        return m, (1, 28, 28)

    def gp():
        # as gc, on an even size and a pooling without crop at the front: a grouped first
        # convolution that can take two pixels per beat (--in-beat 12)
        return nn.Sequential(nn.Conv2d(6, 4, 3, groups=2), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(4, 8, 3, padding=1, groups=4), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(8 * 2 * 2, 5)), (6, 12, 12)

    def gq():
        # as gp with a second convolution without padding: 8 x 8 of the first one's 10 x 10
        # outputs are used, so it can take four pixels per beat (--in-beat 24)
        return nn.Sequential(nn.Conv2d(6, 4, 3, groups=2), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(4, 8, 3, groups=4), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(8, 5)), (6, 12, 12)

    def sa():
        # for --shift-add: gq's shapes with three channels in; the weights of the first
        # convolution and the dense layer are sums of two terms 0 or +-2^j (j = -4 .. -1), a few
        # of them at the ends of Q4.4 (-8 is the largest shift there); those of the grouped
        # convolution are 0 or +-2^j. Exact with 4 or more fractional bits
        import torch
        m = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(4, 8, 3, groups=4), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(8, 5))
        def term(w):
            return torch.randint(-1, 2, w.shape) * 2.0 ** torch.randint(-4, 0, w.shape)
        with torch.no_grad():
            for i in (0, 7):
                m[i].weight.copy_(term(m[i].weight) + term(m[i].weight))
                m[i].weight.view(-1)[:3] = torch.tensor([-8.0, 6.0, -7.9375])
            m[3].weight.copy_(term(m[3].weight))
        return m, (3, 12, 12)

    # in this order: every model's random weights (and hash) stay as before the later ones
    # were added (c1, c2 first, then l18, l32, then the MLPs, then sigout, then dw, gc, dct,
    # then gp, gq, then sa)
    return {"c1": c1, "c2": c2, "l18": colour_cnn(18), "l32": colour_cnn(32),
            "leaky3": mlp(nn.LeakyReLU(0.125)), "sigmoid": mlp(nn.Sigmoid()), "tanh": mlp(nn.Tanh()),
            "sigout": sigout, "dw": dw, "gc": gc, "dct": dct, "gp": gp, "gq": gq, "sa": sa}

def export(out):
    import torch
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(7)
    for name, mk in models().items():
        m, shape = mk()
        m.eval()
        x = torch.zeros(1, *shape)
        path = os.path.join(out, name + ".onnx")
        torch.onnx.export(m, x, path, input_names=["x"], output_names=["y"], dynamo=False)
        write_inputs(os.path.join(out, "inputs_" + name + ".txt"), int(np.prod(shape)), m(x).shape[1])
    # c1 with auto_pad SAME_UPPER instead of explicit pads
    g = onnx.load(os.path.join(out, "c1.onnx"))
    for n in g.graph.node:
        if n.op_type == "Conv":
            attrs = [a for a in n.attribute if a.name != "pads"]
            del n.attribute[:]
            n.attribute.extend(attrs + [helper.make_attribute("auto_pad", "SAME_UPPER")])
    onnx.save(g, os.path.join(out, "c1_same.onnx"))
    write_inputs(os.path.join(out, "inputs_c1_same.txt"), 3 * 16 * 16, 10)

def write_inputs(path, n_in, n_out):
    rng = np.random.default_rng(n_in)
    vecs = [rng.integers(-256, 256, n_in) for _ in range(20)]
    vecs.append(np.full(n_in, 32767)); vecs.append(np.full(n_in, -32768))
    vecs.append(np.zeros(n_in, dtype=int))
    with open(path, "w") as f:
        f.write(f"frac {F}\nhash 0x0\ninputs {n_in}\noutputs {n_out}\n")
        for v in vecs:
            f.write("in " + " ".join(map(str, v)) + "\n")
            f.write("out " + " ".join(["0"] * n_out) + " argmax 0\n")

def read_golden(path):
    ls = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    ins = [list(map(int, l[1:])) for l in ls if l[0] == "in"]
    outs = [list(map(int, l[1:l.index("argmax")])) for l in ls if l[0] == "out"]
    return ins, outs

def read_format(path):
    """(frac, bits) of a golden file; bits 16 without a 'bits' line."""
    hdr = dict(l.split()[:2] for l in open(path) if len(l.split()) >= 2 and l.split()[0] in ("frac", "bits"))
    return int(hdr["frac"]), int(hdr.get("bits", 16))

def narrow(src, out, bits, frac):
    """The input vectors of src (any format) in Q(bits-frac).frac: round to nearest, saturate."""
    f0, _ = read_format(src)
    lo, hi = -2 ** (bits - 1), 2 ** (bits - 1) - 1
    ins, outs = read_golden(src)
    with open(out, "w") as fh:
        fh.write(f"frac {frac}\nbits {bits}\nhash 0x0\ninputs {len(ins[0])}\noutputs {len(outs[0])}\n")
        for x in ins:
            v = np.clip(np.floor(np.array(x) * 2.0 ** (frac - f0) + 0.5), lo, hi).astype(np.int64)
            fh.write("in " + " ".join(map(str, v)) + "\n")
            fh.write("out " + " ".join(["0"] * len(outs[0])) + " argmax 0\n")

# ---- operator variants of the 784-64-10 MLP (fixfold's importer) ----

OPSET = 17
IR_VERSION = 9  # onnxruntime 1.31 reads up to IR 13; onnx 1.23 would write 14

def model(name, nodes, inits, in_shape, out="logits", check=True):
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, ["batch", 10])],
        [numpy_helper.from_array(v, k) for k, v in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                          ir_version=IR_VERSION, producer_name="fixfold test_models")
    if check:  # bad_no_flatten is invalid ONNX on purpose
        onnx.checker.check_model(m, full_check=True)
    return m

def cnn(name, conv=None, pool=None, flat_input=False, chans=4, c_in=1):
    """Reshape -> Conv 3x3 -> Relu -> MaxPool 2 -> Flatten -> Gemm 10, with extra Conv / MaxPool
    attributes; valid ONNX (checked) unless the groups do not divide the channels. The 784
    inputs are c_in channels of a square image (c_in 1, 4, 16: 28x28, 14x14, 7x7)."""
    conv, pool = dict(conv or {}), dict(pool or {})
    rng = np.random.default_rng(1)
    groups = conv.get("group", 1)
    side = math.isqrt(784 // c_in)
    assert c_in * side * side == 784
    pads = conv.get("pads", [0] * 4)  # [top, left, bottom, right]
    stride = conv.get("strides", [1, 1])[0]
    dil = conv.get("dilations", [1, 1])[0]
    conv_side = (side + pads[0] + pads[2] - (2 * dil + 1)) // stride + 1
    k, ps = pool.get("kernel_shape", [2, 2])[0], pool.get("strides", [2, 2])[0]
    ppads = pool.get("pads", [0] * 4)
    pool_side = (conv_side + ppads[0] + ppads[2] - k) // ps + 1
    n = chans * pool_side * pool_side
    pool.setdefault("kernel_shape", [2, 2])
    pool.setdefault("strides", [2, 2])
    f32 = np.float32
    inits = {"shape": np.array([-1, c_in, side, side], np.int64),
             "cw": rng.normal(size=(chans, max(1, c_in // groups), 3, 3)).astype(f32), "cb": np.zeros(chans, f32),
             "dw": rng.normal(size=(10, n)).astype(f32), "db": np.zeros(10, f32)}
    nodes = [helper.make_node("Reshape", ["x", "shape"], ["img"])] if not flat_input else []
    nodes += [
        helper.make_node("Conv", ["x" if flat_input else "img", "cw", "cb"], ["c"], kernel_shape=[3, 3], **conv),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("MaxPool", ["r"], ["p"], **pool),
        helper.make_node("Flatten", ["p"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "dw", "db"], ["logits"], transB=1),
    ]
    if flat_input:  # Conv on [batch, 784]: invalid ONNX on purpose
        del inits["shape"]
        return model(name, nodes, inits, ["batch", 784], check=False)
    return model(name, nodes, inits, ["batch", 784], check=c_in % groups == 0 and chans % groups == 0)

def const(name, value):
    return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value, name + "_t"))

def variants(src, golden, out_dir):
    import onnxruntime as ort
    os.makedirs(out_dir, exist_ok=True)
    g = onnx.load(src).graph
    t = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    gemms = [n for n in g.node if n.op_type == "Gemm"]
    w1, b1 = t[gemms[0].input[1]], t[gemms[0].input[2]]  # [64, 784], [64]
    w2, b2 = t[gemms[1].input[1]], t[gemms[1].input[2]]  # [10, 64], [10]
    f32 = np.float32
    flat = ["batch", 784]
    img = ["batch", 1, 28, 28]
    vs = {
        # MatMul with input-major weights, separate Add; bias as [1, 10]
        "ok_matmul_add": model("matmul_add", [
            helper.make_node("MatMul", ["x", "w1t"], ["h"]),
            helper.make_node("Add", ["h", "b1"], ["hb"]),
            helper.make_node("Relu", ["hb"], ["r"]),
            helper.make_node("MatMul", ["r", "w2t"], ["o"]),
            helper.make_node("Add", ["b2", "o"], ["logits"]),  # constant first
        ], {"w1t": w1.T.copy(), "b1": b1, "w2t": w2.T.copy(), "b2": b2.reshape(1, 10)}, flat),
        # image input, Flatten, Gemm transB = 0, Dropout, weights as Constant node, Softmax
        "ok_flatten_softmax": model("flatten_softmax", [
            helper.make_node("Flatten", ["x"], ["f"], axis=1),
            helper.make_node("Gemm", ["f", "w1t", "b1"], ["h"], transB=0),
            helper.make_node("Relu", ["h"], ["r"]),
            helper.make_node("Dropout", ["r"], ["d"]),
            const("w2", w2),
            helper.make_node("Gemm", ["d", "w2", "b2"], ["o"], transB=1),
            helper.make_node("Softmax", ["o"], ["logits"], axis=1),
        ], {"w1t": w1.T.copy(), "b1": b1, "b2": b2}, img),
        # Reshape + Identity, alpha/beta scaling (powers of two: exact)
        "ok_reshape_alpha": model("reshape_alpha", [
            helper.make_node("Reshape", ["x", "shape"], ["f"]),
            helper.make_node("Identity", ["f"], ["i"]),
            helper.make_node("Gemm", ["i", "w1h", "b1"], ["h"], transB=1, alpha=2.0),
            helper.make_node("Relu", ["h"], ["r"]),
            helper.make_node("Gemm", ["r", "w2", "b2d"], ["logits"], transB=1, beta=0.5),
        ], {"shape": np.array([-1, 784], np.int64), "w1h": (w1 / f32(2)).astype(f32), "b1": b1,
            "w2": w2, "b2d": (b2 * f32(2)).astype(f32)}, img),
        # must be rejected: unsupported activation
        "bad_elu": model("elu", [
            helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
            helper.make_node("Elu", ["h"], ["r"]),
            helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
        ], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, flat),
        # must be rejected: LeakyRelu slope that is not 2^-k (PyTorch default 0.01)
        "bad_leaky_alpha": model("leaky_alpha", [
            helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
            helper.make_node("LeakyRelu", ["h"], ["r"], alpha=0.01),
            helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
        ], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, flat),
        # must be rejected: dense layer on the image without Flatten
        "bad_no_flatten": model("no_flatten", [
            helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
            helper.make_node("Relu", ["h"], ["r"]),
            helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
        ], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, img, check=False),
    }
    # must be rejected (Conv / MaxPool settings fixfold does not build)
    vs["bad_conv_pad"] = cnn("conv_pad", conv={"pads": [1, 1, 0, 0]})  # top / left only
    vs["bad_conv_stride"] = cnn("conv_stride", conv={"strides": [2, 2]})
    vs["bad_conv_dilation"] = cnn("conv_dilation", conv={"dilations": [2, 2]})
    # groups that do not divide the input channels (4 in 3), the output channels (3 in 2)
    vs["bad_conv_group_c"] = cnn("conv_group_c", conv={"group": 3}, c_in=4, chans=3)
    vs["bad_conv_group_o"] = cnn("conv_group_o", conv={"group": 2}, c_in=4, chans=3)
    vs["bad_conv_flat"] = cnn("conv_flat", flat_input=True)
    vs["bad_pool_stride"] = cnn("pool_stride", pool={"strides": [1, 1]})
    vs["bad_pool_pad"] = cnn("pool_pad", pool={"pads": [1, 1, 1, 1]})
    # must be rejected: weights are a graph input, not a constant
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
         helper.make_node("Relu", ["h"], ["r"]),
         helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1)],
        "weight_input",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, flat),
         helper.make_tensor_value_info("w1", TensorProto.FLOAT, [64, 784])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])],
        [numpy_helper.from_array(v, k) for k, v in {"b1": b1, "w2": w2, "b2": b2}.items()],
    )
    vs["bad_weight_input"] = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                                               ir_version=IR_VERSION)

    ins, _ = read_golden(golden)
    x = (np.array(ins, dtype=np.float32) / 2 ** F)
    ref = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    want = ref.run(None, {ref.get_inputs()[0].name: x})[0].argmax(1)
    for name, m in vs.items():
        path = os.path.join(out_dir, name + ".onnx")
        onnx.save(m, path)
        if name.startswith("ok_"):
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            shape = [d.dim_value or -1 for d in m.graph.input[0].type.tensor_type.shape.dim]
            got = sess.run(None, {"x": x.reshape([len(x)] + shape[1:])})[0].argmax(1)
            if not (got == want).all():
                raise SystemExit(f"{name}: onnxruntime argmax differs from {src}")
    print(f"variants: {len(vs)} graphs in {out_dir}, ok_* agree with {os.path.basename(src)} (onnxruntime)")

# ---- independent integer model (numpy), the arithmetic of fixfold's reference model ----
#   acc = (bias << F) + sum x * w (exact), result = saturateB (acc >> F), then the activation;
#   the last layer with multipliers saturates to 16 bits instead of B;
#   Sigmoid / Tanh by a 1024-entry table over [-8, 8), entry i = g(-8 + (i + 1/2) / 64)

def to_fixed(x):
    return np.clip(np.floor(x * 2.0 ** F + 0.5), -2 ** (B - 1), 2 ** (B - 1) - 1).astype(np.int64)

def sat(x, bits=None):
    bits = bits or B
    return np.clip(x, -2 ** (bits - 1), 2 ** (bits - 1) - 1)

def table(g):
    return to_fixed(g(-8 + (np.arange(1024) + 0.5) / 64))

def table_act(v, g):
    one = 1 << F
    idx = np.clip(v + 8 * one, 0, 16 * one - 1)
    idx = idx >> (F - 6) if F >= 6 else idx << (6 - F)
    return table(g)[idx]

def int_forward(path, x):
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            init[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim][1:]
    v = x.reshape(shape).astype(np.int64)
    last = max(i for i, n in enumerate(g.node) if n.op_type in ("Conv", "Gemm"))
    for i, n in enumerate(g.node):
        out_bits = 16 if i == last else B
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        op = n.op_type
        if op == "Constant":
            continue
        if op == "Conv":
            w = to_fixed(init[n.input[1]]); b = to_fixed(init[n.input[2]])
            k = w.shape[2]
            p = list(attrs["pads"])[0] if "pads" in attrs else (k - 1) // 2
            groups = attrs.get("group", 1)
            vp = np.pad(v, ((0, 0), (p, p), (p, p)))
            c, h, wd = vp.shape
            ho, wo = h - k + 1, wd - k + 1
            o = w.shape[0]
            cg, og = c // groups, o // groups  # input channels and outputs per group
            out = np.zeros((o, ho, wo), dtype=np.int64)
            for y in range(ho):
                for xx in range(wo):
                    for gi in range(groups):
                        patch = vp[gi * cg:(gi + 1) * cg, y:y + k, xx:xx + k]
                        acc = (b[gi * og:(gi + 1) * og] << F) + np.tensordot(w[gi * og:(gi + 1) * og], patch, axes=3)
                        out[gi * og:(gi + 1) * og, y, xx] = sat(acc >> F, out_bits)
            v = out
        elif op == "Relu":
            v = np.maximum(v, 0)
        elif op == "LeakyRelu":
            s = int(round(-np.log2(attrs["alpha"])))
            assert 2.0 ** -s == attrs["alpha"], "LeakyRelu alpha not 2^-k"
            v = np.where(v < 0, v >> s, v)
        elif op == "Sigmoid":
            v = table_act(v, lambda t: 1 / (1 + np.exp(-t)))
        elif op == "Tanh":
            v = table_act(v, np.tanh)
        elif op == "MaxPool":
            k = 2
            c, h, wd = v.shape
            v = v[:, :h // k * k, :wd // k * k].reshape(c, h // k, k, wd // k, k).max(axis=(2, 4))
        elif op == "Flatten":
            v = v.reshape(-1)
        elif op == "Reshape":
            v = v.reshape([int(d) for d in init[n.input[1]][1:]])
        elif op == "Gemm":
            assert attrs.get("transB", 0) == 1 and attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0
            w = to_fixed(init[n.input[1]]); b = to_fixed(init[n.input[2]])
            v = sat(((b << F) + w @ v.reshape(-1)) >> F, out_bits)
        else:
            raise SystemExit("numpy model: unexpected op " + op)
    return v.reshape(-1)

def normal(x):
    """Not one of the saturation vectors (every input at the format's end)."""
    return max(abs(v) for v in x) < min(1000, 2 ** (B - 1) - 1)

def check(path, golden):
    global F, B
    F, B = read_format(golden)
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    shape = [1] + [d.dim_value for d in onnx.load(path).graph.input[0].type.tensor_type.shape.dim][1:]
    ins, outs = read_golden(golden)
    exact = argmax_same = 0
    worst = 0.0
    for x, y in zip(ins, outs):
        ref = int_forward(path, np.array(x))
        exact += list(ref) == y
        xf = (np.array(x, dtype=np.float32) / 2 ** F).reshape(shape)
        yf = sess.run(None, {sess.get_inputs()[0].name: xf})[0].reshape(-1)
        if normal(x):
            worst = max(worst, float(np.max(np.abs(yf - np.array(y) / 2 ** F))))
            argmax_same += int(np.argmax(yf)) == int(np.argmax(y))
    n_small = sum(normal(x) for x in ins)
    name = os.path.splitext(os.path.basename(path))[0]
    print(f"{name} (Q{B - F}.{F}): numpy integer model {exact}/{len(ins)} bit-exact with {golden}; "
          f"float (onnxruntime) on {n_small} normal vectors: argmax {argmax_same}/{n_small}, "
          f"largest difference {worst:.4f}")
    return exact == len(ins)

if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "models" and len(args) == 1:
        export(args[0])
    elif cmd == "variants" and len(args) == 3:
        variants(*args)
    elif cmd == "check" and len(args) == 2:
        sys.exit(0 if check(*args) else 1)
    elif cmd == "narrow" and len(args) == 4:
        narrow(args[0], args[1], int(args[2]), int(args[3]))
    else:
        sys.exit(__doc__)
