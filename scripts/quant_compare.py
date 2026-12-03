# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
"""Compare Q formats (--frac) of a model on labelled data: accuracy and per-layer activations.

  uv run --no-project --with numpy --with matplotlib --with onnx python scripts/quant_compare.py \\
      tests/models/mnist_mlp.onnx MNIST_TEST.csv [--fracs 8,9,10,11,12] [-n 10000] [-o OUT.png]

MNIST_TEST.csv: one image per line, label then 784 pixels 0..255 (the common mnist_test.csv).
Inputs as the models' metadata says (tests/models/README.md): x = pixel / 252.45 + 0.01.

Per Q format f:
  - accuracy from fixfold's own reference model (`fixfold golden --frac f`, bit-exact with the
    hardware and the C target), against the labels and against the float model's argmax;
  - per layer with multipliers (Gemm, Conv): the value before the activation, acc >> f, from a
    batched numpy copy of fixfold's arithmetic (docs/formats.md, section 1). Its outputs are
    checked bit-exact against fixfold's; then it reports how often a layer saturates (outside
    the 16-bit range, |v| >= 2^(15-f)) and the RMS error against the float model's value;
  - weights and biases that saturate when quantized.
The figure: per layer, a histogram of the float pre-activation values (log scale) with the
range limit of every format, and the saturation and error per format.
Needs fixfold built (`cabal build`); ReLU / LeakyReLU only (no Sigmoid / Tanh tables).
"""
import argparse
import os
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import onnx
from onnx import helper, numpy_helper
from numpy.lib.stride_tricks import sliding_window_view


def to_fixed(x, f):
    """fixfold's toFixed: round to nearest (ties up), saturate to 16 bit."""
    return np.clip(np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** f + 0.5), -32768, 32767).astype(np.int64)


def load_ops(path):
    """The model as a list of (op, attrs, params) in graph order."""
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            init[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim][1:]
    ops = []
    for n in g.node:
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        op = n.op_type
        if op == "Constant":
            continue
        if op == "Gemm":
            if not (a.get("transB", 0) == 1 and a.get("alpha", 1.0) == 1.0 and a.get("beta", 1.0) == 1.0):
                raise SystemExit("Gemm: only transB=1, alpha=beta=1")
            ops.append(("Gemm", a, (init[n.input[1]].astype(np.float64), init[n.input[2]].astype(np.float64))))
        elif op == "Conv":
            p = list(a.get("pads", [0, 0, 0, 0]))
            if len(set(p)) != 1 or list(a.get("strides", [1, 1])) != [1, 1]:
                raise SystemExit("Conv: only stride 1 and equal padding")
            ops.append(("Conv", {"p": p[0]}, (init[n.input[1]].astype(np.float64), init[n.input[2]].astype(np.float64))))
        elif op == "Reshape":
            ops.append(("Reshape", {"shape": [int(d) for d in init[n.input[1]][1:]]}, None))
        elif op == "Flatten":
            ops.append(("Reshape", {"shape": [-1]}, None))
        elif op == "MaxPool":
            ops.append(("MaxPool", {"k": a["kernel_shape"][0]}, None))
        elif op in ("Relu", "LeakyRelu", "Sigmoid", "Tanh"):
            ops.append((op, a, None))
        else:
            raise SystemExit(f"unsupported op {op}")
    return shape, ops


def conv(v, w, p):
    """v: N x C x H x W, w: O x C x K x K; sum over C x K x K (no bias)."""
    k = w.shape[2]
    vp = np.pad(v, ((0, 0), (0, 0), (p, p), (p, p)))
    win = sliding_window_view(vp, (k, k), axis=(2, 3))            # N C Ho Wo K K
    return np.einsum("nchwij,ocij->nohw", win, w, optimize=True)


def run(ops, x, frac=None):
    """Batched forward pass. frac None: float. Returns the outputs and, per Gemm/Conv, the value
    before the activation (float model: real values; integer model: acc >> f, before saturation)."""
    v, pre = x, []
    for op, a, prm in ops:
        if op in ("Gemm", "Conv"):
            w, b = prm
            if frac is not None:
                w, b = to_fixed(w, frac), to_fixed(b, frac)
            if op == "Gemm":
                v = v.reshape(len(v), -1)
                acc = v @ w.T + (b << frac if frac is not None else b)
            else:
                acc = conv(v, w, a["p"]) + (b << frac if frac is not None else b)[None, :, None, None]
            if frac is not None:
                acc = acc >> frac
                pre.append(acc)
                v = np.clip(acc, -32768, 32767)
            else:
                pre.append(acc)
                v = acc
        elif op == "Reshape":
            v = v.reshape([len(v)] + a["shape"])
        elif op == "MaxPool":
            k = a["k"]
            n, c, h, wd = v.shape
            v = v[:, :, :h // k * k, :wd // k * k].reshape(n, c, h // k, k, wd // k, k).max(axis=(3, 5))
        elif op == "Relu":
            v = np.maximum(v, 0)
        elif op == "LeakyRelu":
            s = int(round(-np.log2(a["alpha"])))
            v = np.where(v < 0, v >> s if frac is not None else v * a["alpha"], v)
        else:
            raise SystemExit(f"{op}: table activations are not modelled here")
    return v.reshape(len(v), -1), pre


def run_chunked(ops, x, frac=None, chunk=500):
    outs, pres = [], None
    for i in range(0, len(x), chunk):
        o, p = run(ops, x[i:i + chunk], frac)
        outs.append(o)
        pres = [[q] for q in p] if pres is None else [ps + [q] for ps, q in zip(pres, p)]
    return np.concatenate(outs), [np.concatenate(p) for p in pres]


def fixfold_exe():
    """The fixfold program of this repository (built by `cabal build`)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run(["cabal", "list-bin", "-v0", "exe:fixfold"], cwd=root, check=True,
                       capture_output=True, text=True)
    return r.stdout.strip()


def fixfold_golden(exe, model, raw, n_out, frac, tmp):
    """Outputs of fixfold's reference model (`fixfold golden`) on the raw inputs."""
    inp, out = os.path.join(tmp, f"in{frac}.txt"), os.path.join(tmp, f"out{frac}.txt")
    with open(inp, "w") as fh:
        fh.write(f"frac {frac}\nhash 0x0\ninputs {raw.shape[1]}\noutputs {n_out}\n")
        zeros = "out " + " ".join(["0"] * n_out) + " argmax 0\n"
        for r in raw:
            fh.write("in " + " ".join(map(str, r)) + "\n" + zeros)
    subprocess.run([exe, "golden", model, inp, "--frac", str(frac), "--out", out],
                   check=True, capture_output=True)
    ys = [list(map(int, l.split()[1:l.split().index("argmax")])) for l in open(out) if l.startswith("out ")]
    return np.array(ys, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("data", help="CSV: label, 784 pixels per line")
    ap.add_argument("--fracs", default="8,9,10,11,12", help="fractional bits to compare (default 8,9,10,11,12)")
    ap.add_argument("-n", type=int, default=10000, help="images (default 10000)")
    ap.add_argument("-o", "--out", default=None, help="figure (default: MODEL_quant.png)")
    a = ap.parse_args()
    fracs = [int(f) for f in a.fracs.split(",")]
    name = os.path.splitext(os.path.basename(a.model))[0]

    d = np.loadtxt(a.data, delimiter=",", dtype=np.int64, max_rows=a.n)
    labels, pix = d[:, 0], d[:, 1:]
    xf = pix / 252.45 + 0.01
    shape, ops = load_ops(a.model)
    xshape = [len(xf)] + shape

    yf, pre_f = run_chunked(ops, xf.reshape(xshape))
    float_arg = yf.argmax(1)
    layers = [f"{o[0]} {o[2][0].shape[0]}" for o in ops if o[0] in ("Gemm", "Conv")]
    layers = [f"L{i}: {l}" for i, l in enumerate(layers)]

    print(f"{name}: {len(labels)} images; float model: accuracy {np.mean(float_arg == labels):.2%}")
    for i, (l, p) in enumerate(zip(layers, pre_f)):
        print(f"  {l}: float pre-activation range [{p.min():.3f}, {p.max():.3f}], "
              f"99.9% of |v| <= {np.quantile(np.abs(p), 0.999):.3f}")
    params = [o[2] for o in ops if o[0] in ("Gemm", "Conv")]
    print(f"  weights max |w| {max(np.abs(w).max() for w, _ in params):.4f}, "
          f"biases max |b| {max(np.abs(b).max() for _, b in params):.4f}")

    rows = []
    exe = fixfold_exe()
    with tempfile.TemporaryDirectory() as tmp:
        for f in fracs:
            raw = to_fixed(xf, f)
            yi, pre_i = run_chunked(ops, raw.reshape(xshape), f)
            yg = fixfold_golden(exe, a.model, raw, yf.shape[1], f, tmp)
            exact = np.mean(np.all(yi == yg, axis=1))
            if exact < 1:
                print(f"  WARNING Q{16 - f}.{f}: numpy model bit-exact with fixfold on only {exact:.2%}")
            # fixfold's argmax: the first maximum (as np.argmax)
            arg = yg.argmax(1)
            lim = 2 ** (15 - f)
            sat = [np.mean((p >= 32768) | (p < -32768)) for p in pre_i]
            rms = [np.sqrt(np.mean((np.clip(p, -32768, 32767) / 2 ** f - q) ** 2)) for p, q in zip(pre_i, pre_f)]
            ties = np.mean((yg == yg.max(1, keepdims=True)).sum(1) > 1)
            psat = sum(int(np.sum(np.abs(to_fixed(w, f)) == 32767) + np.sum(to_fixed(w, f) == -32768)
                           + np.sum(np.abs(to_fixed(b, f)) == 32767) + np.sum(to_fixed(b, f) == -32768)) for w, b in params)
            pzero = sum(int(np.sum((to_fixed(w, f) == 0) & (w != 0))) for w, _ in params)
            nw = sum(w.size for w, _ in params)
            rows.append(dict(f=f, lim=lim, acc=np.mean(arg == labels), agree=np.mean(arg == float_arg),
                             sat=sat, rms=rms, ties=ties, exact=exact, psat=psat, pzero=pzero / nw))
            print(f"  Q{16 - f}.{f} (range +-{lim}): accuracy {rows[-1]['acc']:.2%}, "
                  f"argmax = float {rows[-1]['agree']:.2%}, output ties {ties:.2%}, "
                  f"numpy = fixfold {exact:.0%}; params saturated {psat}, weights rounded to 0 {pzero / nw:.1%}")
            for l, s, r in zip(layers, sat, rms):
                print(f"      {l}: saturated {s:.3%}, RMS error {r:.5f}")

    plot(name, layers, pre_f, rows, float_arg, labels, a.out or f"{name}_quant.png")


def plot(name, layers, pre_f, rows, float_arg, labels, out):
    nl = len(layers)
    fig, axs = plt.subplots(nl + 1, 2, figsize=(13, 3.2 * (nl + 1)), squeeze=False,
                            gridspec_kw={"width_ratios": [2.2, 1]})
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(rows)))
    for i, (l, p) in enumerate(zip(layers, pre_f)):
        ax = axs[i, 0]
        v = p.reshape(-1)
        m = np.abs(v).max()
        span = 1.08 * max([m] + [r["lim"] for r in rows if r["lim"] <= 2 * m])
        ax.hist(v, bins=200, range=(-span, span), color="0.45", log=True)
        for r, c in zip(rows, colors):
            if r["lim"] <= span:
                for s in (-1, 1):
                    ax.axvline(s * r["lim"], color=c, lw=1.5, ls="--",
                               label=f"Q{16 - r['f']}.{r['f']}: +-{r['lim']}" if s > 0 else None)
        ax.set_title(f"{l}: float pre-activation values ({v.size:,}), "
                     f"range [{v.min():.2f}, {v.max():.2f}]", fontsize=10)
        ax.set_xlabel("value")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="upper right")
        ax2 = axs[i, 1]
        x = np.arange(len(rows))
        ax2.bar(x - 0.2, [100 * r["sat"][i] for r in rows], 0.4, color="#c0392b", label="saturated %")
        ax2.set_ylabel("saturated %", color="#c0392b")
        ax2.set_ylim(0, max(0.1, 1.15 * max(100 * r["sat"][i] for r in rows)))
        ax3 = ax2.twinx()
        ax3.bar(x + 0.2, [r["rms"][i] for r in rows], 0.4, color="#2471a3", label="RMS error")
        ax3.set_ylabel("RMS error", color="#2471a3")
        ax3.set_yscale("log")
        ax2.set_xticks(x, [f"Q{16 - r['f']}.{r['f']}" for r in rows])
        ax2.set_title(f"{l}: saturation and error vs float", fontsize=10)
    ax = axs[nl, 0]
    x = np.arange(len(rows))
    acc = [100 * r["acc"] for r in rows]
    agr = [100 * r["agree"] for r in rows]
    ax.bar(x - 0.2, acc, 0.4, color="#2471a3", label="accuracy (labels)")
    ax.bar(x + 0.2, agr, 0.4, color="#7d3c98", label="argmax = float model")
    fa = 100 * np.mean(float_arg == labels)
    ax.axhline(fa, color="k", ls=":", lw=1, label=f"float accuracy {fa:.2f}%")
    lo = min(acc + agr + [fa])
    ax.set_ylim(max(0, lo - max(1.0, (100 - lo) * 0.5)), 100.2)
    for xi, (u, w) in enumerate(zip(acc, agr)):
        ax.text(xi - 0.2, u, f"{u:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + 0.2, w, f"{w:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"Q{16 - r['f']}.{r['f']}" for r in rows])
    ax.set_ylabel("%")
    ax.set_title(f"{len(labels):,} images, fixfold reference model (bit-exact with hardware)", fontsize=10, pad=14)
    ax.legend(fontsize=8, loc="lower left")
    axs[nl, 1].axis("off")
    txt = "\n".join(f"Q{16 - r['f']}.{r['f']}: ties {100 * r['ties']:.2f}%, params sat. {r['psat']},\n"
                    f"   weights -> 0: {100 * r['pzero']:.1f}%" for r in rows)
    axs[nl, 1].text(0, 1, txt, va="top", family="monospace", fontsize=9)
    fig.suptitle(f"{name}: Q formats compared", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
