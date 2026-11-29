#!/usr/bin/env python3
"""Accuracy and speed of the 11x11 wave runs, one line per chi.

Left:  (-1)^t C(t) of the 2GPU runs (log scale; drawable only where the sign is right).
Right: seconds per step for gates + BP ("t" on the STEP line): 2GPU solid, 1GPU dotted.
       Observables (n(v,t), cross-cut C(t)) are not included in this time.

Usage (from the repo root):
  python3 -I scripts/plot_ct_and_time.py --dir logs/repro_fixed --chi 10 20 30 40 50 60 70 \
      --out logs/repro_fixed/ct_and_time.png
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
RAMP = ["#9cc4f2", "#6aa4ea", "#3987e5", "#2a6fc4", "#1c5cab", "#13478a", "#0d366b"]  # one hue, light -> dark with chi


def load(path):
    """-> {step: C}, {step: seconds}"""
    C, T = {}, {}
    if not os.path.exists(path):
        return C, T
    for line in open(path):
        m = re.match(r"STEP (\d+)\b", line)
        if m:
            s = int(m[1])
            t = re.search(r"\bt ([\d.]+)\s*$", line)
            c = re.search(r"C_nl ([+-][\d.]+)", line)
            if t:
                T[s] = float(t[1])
            if c:
                C.setdefault(s, float(c[1]))
        elif line.startswith("C_NL "):
            p = line.split()
            C[int(p[1])] = float(p[2])
    return C, T


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_labels(ax, ends, factor):
    """Direct labels at the line ends, pushed apart on a log axis."""
    ends.sort(key=lambda e: -e[1])
    for i in range(1, len(ends)):
        if ends[i][1] > ends[i - 1][1] / factor:
            ends[i][1] = ends[i - 1][1] / factor
    for x, y, label in ends:
        ax.text(x + 0.6, y, label, color=INK2, fontsize=9, va="center")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="logs/repro_fixed")
    ap.add_argument("--chi", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.8), facecolor=SURFACE, gridspec_kw=dict(wspace=0.22))
    style(ax)
    style(bx)
    cols = RAMP[-len(a.chi):]
    cends, tends = [], []
    for chi, col in zip(a.chi, cols):
        C2, T2 = load(f"{a.dir}/2gpu_chi{chi}_s40.log")
        _, T1 = load(f"{a.dir}/1gpu_chi{chi}_s40.log")
        xs = [t for t in sorted(C2) if (-1) ** t * C2[t] > 0]
        if xs:
            ax.plot(xs, [abs(C2[t]) for t in xs], color=col, linewidth=2)
            cends.append([xs[-1], abs(C2[xs[-1]]), f"χ={chi}"])
        xs = [t for t in sorted(T2) if T2[t] > 0]
        if xs:
            bx.plot(xs, [T2[t] for t in xs], color=col, linewidth=2)
            tends.append([xs[-1], T2[xs[-1]], f"χ={chi}"])
        xs = [t for t in sorted(T1) if T1[t] > 0]
        if xs:
            bx.plot(xs, [T1[t] for t in xs], color=col, linewidth=1.4, linestyle=(0, (1, 1.6)))
    end_labels(ax, cends, 1.10)
    end_labels(bx, tends, 1.22)

    ax.set_yscale("log")
    ax.set_xlim(0, 45)
    ax.set_xlabel("Trotter step", color=INK2, fontsize=10)
    ax.set_ylabel("(−1)ᵗ C(t)", color=INK2, fontsize=10)
    ax.set_title("Accuracy: C(t) for each χ (2GPU)", color=INK, fontsize=12, loc="left", pad=10)

    bx.set_yscale("log")
    bx.set_xlim(0, 45)
    bx.set_xlabel("Trotter step", color=INK2, fontsize=10)
    bx.set_ylabel("seconds per step, gates + BP", color=INK2, fontsize=10)
    bx.set_title("Speed: time per step for each χ   (solid 2GPU, dotted 1GPU)", color=INK, fontsize=12, loc="left", pad=10)

    fig.suptitle("11×11 lattice, kick model, cutoff 1e-3, two MI100 (2GPU split) and one MI100 (1GPU)",
                 color=INK2, fontsize=10, x=0.125, ha="left", y=0.995)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
