# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
"""Plot a dense layer's Q8.8 weight matrix from a fixfold ROM file (docs/formats.md, section 4).

  uv run --no-project --with numpy --with matplotlib python scripts/plot_weights.py \\
      clash/examples/DenseExample.weights --nin 8 --nout 4 --pe 2 --simd 1 [-o out.png]

Four panels:
  1. heatmap of W[o][i] (real values, raw / 2^frac)
  2. bipartite graph inputs -> outputs (colour = sign, width = |w|; --threshold hides small edges)
  3. spectrum: singular values; for a square W also the eigenvalues in the complex plane
  4. histogram of the raw integers and how many bits of the 16-bit word they use
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def load_rom(path):
    words = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                words.append([int(v) for v in line.split()])
    return words


def unpack(words, nin, nout, pe, s):
    """Word g*(nin/s) + c holds W[g*pe + k][c*s + j], k = 0..pe-1 (outer), j = 0..s-1 (inner)."""
    if nout % pe or nin % s:
        raise SystemExit(f"nout ({nout}) must be a multiple of pe ({pe}), nin ({nin}) of simd ({s})")
    nf, per_g = nout // pe, nin // s
    if len(words) < nf * per_g:
        raise SystemExit(f"{len(words)} words, layout needs {nf * per_g}")
    W = np.zeros((nout, nin), dtype=np.int64)
    for g in range(nf):
        for c in range(per_g):
            w = words[g * per_g + c]
            if len(w) != pe * s:
                raise SystemExit(f"word {g * per_g + c} has {len(w)} values, expected pe*simd = {pe * s}")
            for k in range(pe):
                for j in range(s):
                    W[g * pe + k, c * s + j] = w[k * s + j]
    return W


def heatmap(ax, Wf):
    lim = max(np.abs(Wf).max(), 1e-9)
    im = ax.imshow(Wf, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    nout, nin = Wf.shape
    if nout * nin <= 400:
        for o in range(nout):
            for i in range(nin):
                ax.text(i, o, f"{Wf[o, i]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(Wf[o, i]) > 0.6 * lim else "black")
    if nin <= 32:
        ax.set_xticks(range(nin))
    if nout <= 32:
        ax.set_yticks(range(nout))
    ax.set_xlabel("input i")
    ax.set_ylabel("output o")
    ax.set_title("W[o][i]")
    plt.colorbar(im, ax=ax, fraction=0.046)


def bipartite(ax, Wf, threshold):
    nout, nin = Wf.shape
    yi = np.linspace(1, 0, nin)
    yo = np.linspace(1, 0, nout) if nout > 1 else np.array([0.5])
    lim = max(np.abs(Wf).max(), 1e-9)
    order = np.argsort(np.abs(Wf), axis=None)        # strong edges drawn last (on top)
    shown = 0
    for flat in order:
        o, i = divmod(flat, nin)
        w = Wf[o, i]
        if abs(w) < threshold:
            continue
        shown += 1
        ax.plot([0, 1], [yi[i], yo[o]], color="#c0392b" if w > 0 else "#2471a3",
                lw=0.3 + 3.5 * abs(w) / lim, alpha=0.25 + 0.7 * abs(w) / lim, solid_capstyle="round")
    ax.scatter(np.zeros(nin), yi, s=40, c="k", zorder=3)
    ax.scatter(np.ones(nout), yo, s=40, c="k", zorder=3)
    if nin <= 32:
        for i in range(nin):
            ax.text(-0.04, yi[i], f"x{i}", ha="right", va="center", fontsize=8)
    if nout <= 32:
        for o in range(nout):
            ax.text(1.04, yo[o], f"y{o}", ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.2, 1.2)
    ax.axis("off")
    ax.set_title(f"bipartite graph (red +, blue -), {shown}/{Wf.size} edges"
                 + (f" with |w| >= {threshold}" if threshold > 0 else ""))


def spectrum(ax, Wf):
    nout, nin = Wf.shape
    sv = np.linalg.svd(Wf, compute_uv=False)
    if nout == nin:
        ev = np.linalg.eigvals(Wf)
        t = np.linspace(0, 2 * np.pi, 200)
        r = sv[0]
        ax.plot(r * np.cos(t), r * np.sin(t), "k:", lw=0.8, label=f"|z| = sigma_max = {r:.3f}")
        ax.plot(np.cos(t), np.sin(t), color="0.6", lw=0.8, label="|z| = 1")
        ax.scatter(ev.real, ev.imag, c="#8e44ad", zorder=3, label="eigenvalues")
        ax.axhline(0, color="0.8", lw=0.5)
        ax.axvline(0, color="0.8", lw=0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Re")
        ax.set_ylabel("Im")
        ax.set_title("eigenvalues of W (complex plane)")
        ax.legend(fontsize=7, loc="upper right")
        return
    ax.bar(range(len(sv)), sv, color="#8e44ad")
    for k, v in enumerate(sv):
        ax.text(k, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    ax.set_xticks(range(len(sv)))
    ax.set_xlabel("k")
    ax.set_ylabel("sigma_k")
    ax.set_title(f"singular values ({nout}x{nin} is not square: no eigenvalues)\n"
                 f"energy in first k: " + ", ".join(f"{e:.0%}" for e in energy[:8]), fontsize=9)


def histogram(ax, W, frac):
    raw = W.ravel()
    ax.hist(raw, bins=min(64, max(8, raw.size // 2)), color="#16a085", edgecolor="white")
    ax.axvline(0, color="k", lw=0.6)
    for edge in (-32768, 32767):
        if (raw == edge).any():
            ax.axvline(edge, color="r", lw=1, ls="--")
    m = int(np.abs(raw).max())
    bits = m.bit_length() + 1                       # incl. sign
    ax.set_xlabel(f"raw integer (value = raw / 2^{frac})")
    ax.set_ylabel("count")
    sat = int(((raw == -32768) | (raw == 32767)).sum())
    ax.set_title(f"max |raw| = {m} ({m / 2 ** frac:.3f}): {bits} of 16 bits used, "
                 f"{16 - bits} unused integer bits\nsaturated: {sat}, zeros: {int((raw == 0).sum())}",
                 fontsize=9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("--nin", type=int, required=True)
    ap.add_argument("--nout", type=int, required=True)
    ap.add_argument("--pe", type=int, default=1, help="outputs in parallel (--pe of fixfold)")
    ap.add_argument("--simd", type=int, default=1, help="inputs per output and cycle (--simd)")
    ap.add_argument("--frac", type=int, default=8, help="fractional bits (default 8: Q8.8)")
    ap.add_argument("--threshold", type=float, default=0.0, help="hide edges with |w| below this")
    ap.add_argument("-o", "--out", help="output PNG (default: WEIGHTS.png)")
    a = ap.parse_args()

    W = unpack(load_rom(a.weights), a.nin, a.nout, a.pe, a.simd)
    Wf = W / 2 ** a.frac
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    print(f"W ({a.nout}x{a.nin}), raw:\n{W}\nreal:\n{Wf}")

    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    heatmap(axs[0, 0], Wf)
    bipartite(axs[0, 1], Wf, a.threshold)
    spectrum(axs[1, 0], Wf)
    histogram(axs[1, 1], W, a.frac)
    fig.suptitle(f"{a.weights}: {a.nout}x{a.nin}, Q{16 - a.frac}.{a.frac}, pe={a.pe}, simd={a.simd}")
    fig.tight_layout()
    out = a.out or a.weights + ".png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
