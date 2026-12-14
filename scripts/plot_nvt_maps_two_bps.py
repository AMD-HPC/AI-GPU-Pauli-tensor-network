#!/usr/bin/env python3
"""Maps of the Pauli weight n(v,t) on 21x21 (chi=20, source at the center) at chosen steps:
top row the BP on the squared network (diagonal messages), bottom row the BP on the double
layer (NV_FULL=1, matrix messages). Same tensors, same color scale (log).

Run from the repo root:  python3 scripts/plot_nvt_maps_two_bps.py [out.png] [steps, e.g. 10,24,25,40]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

R = "logs/repro_fixed/normbp/"
NX = NY = 21
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
ROWS = ((r"$\chi$ BP (diagonal approximation)", "21x21_k1_chi20_c10_10_dump.log"),
        (r"$\chi\times\chi$ BP (double layer)", "21x21_k1_chi20_c10_10_full.log"))


def maps(fname):
    out = {}
    for line in open(R + fname, errors="replace"):
        if line.startswith("PAULI_NLOC "):
            q = line.split()
            if len(q) == 2 + NX * NY:
                out[int(q[1])] = np.array(q[2:], float).reshape(NY, NX)
    return out


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "papers/review/figs/nvt_maps_two_bps.png"
    data = [maps(f) for _, f in ROWS]
    last = min(max(d) for d in data)
    steps = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 24, 25, 30, last]
    steps = [t for t in steps if t <= last]
    norm = LogNorm(vmin=1e-3, vmax=1.0)
    fig, axs = plt.subplots(2, len(steps), figsize=(2.3 * len(steps) + 1.3, 5.0), facecolor=SURFACE, squeeze=False)
    for r, (label, _) in enumerate(ROWS):
        for k, t in enumerate(steps):
            ax = axs[r][k]
            m = np.clip(data[r][t], 1e-3, None)
            im = ax.imshow(m, norm=norm, cmap="Blues", interpolation="nearest")
            ax.plot([NX // 2], [NY // 2], marker="x", color="#eb6834", markersize=6, markeredgewidth=1.5)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#c3c2b7")
            ax.set_title(f"step {t}   mean {data[r][t].mean():.3f}", fontsize=9, color=INK2)
            if k == 0:
                ax.set_ylabel(label, fontsize=10, color=INK)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("$n(v,t)$", color=INK2, fontsize=10)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print("wrote", out, "steps", steps)


if __name__ == "__main__":
    main()
