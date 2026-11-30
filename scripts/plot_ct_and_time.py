#!/usr/bin/env python3
"""Accuracy and speed of the 11x11 wave runs, one line per chi.

Left:  (-1)^t C(t) of the 2GPU runs (log scale; drawable only where the sign is right).
Right: steady-state seconds per step for gates + BP ("t" on the STEP line, mean of steps
       26 on) against chi, for 1GPU and 2GPU. Observables (n(v,t), cross-cut C(t)) are not
       included in this time.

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
BLUE, ORANGE = "#2a78d6", "#eb6834"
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
    cends = []
    steady1, steady2 = {}, {}

    def steady(T):  # mean seconds per step once the lattice is filled (steps 26 on)
        late = [T[t] for t in T if t >= 26]
        return sum(late) / len(late) if late else None

    for chi, col in zip(a.chi, cols):
        C2, T2 = load(f"{a.dir}/2gpu_chi{chi}_s40.log")
        _, T1 = load(f"{a.dir}/1gpu_chi{chi}_s40.log")
        xs = [t for t in sorted(C2) if (-1) ** t * C2[t] > 0]
        if xs:
            ax.plot(xs, [abs(C2[t]) for t in xs], color=col, linewidth=2)
            cends.append([xs[-1], abs(C2[xs[-1]]), f"χ={chi}"])
        if steady(T1):
            steady1[chi] = steady(T1)
        if steady(T2):
            steady2[chi] = steady(T2)
    end_labels(ax, cends, 1.10)

    ax.set_yscale("log")
    ax.set_xlim(0, 45)
    ax.set_xlabel("Trotter step", color=INK2, fontsize=10)
    ax.set_ylabel("(−1)ᵗ C(t)", color=INK2, fontsize=10)
    ax.set_title("Accuracy: C(t) for each χ   (1GPU and 2GPU coincide; 2GPU drawn)", color=INK, fontsize=12, loc="left", pad=10)

    # Speed: steady-state seconds per step against chi, one series per configuration.
    for d, col, name, mk in ((steady1, ORANGE, "1GPU (one MI100)", "s"), (steady2, BLUE, "2GPU split (two MI100)", "o")):
        xs = sorted(d)
        bx.plot(xs, [d[x] for x in xs], color=col, linewidth=2, marker=mk, markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        for x in xs:
            bx.annotate(f"{d[x]:.0f}" if d[x] >= 10 else f"{d[x]:.1f}", (x, d[x]), color=INK2, fontsize=8.5,
                        textcoords="offset points", xytext=(0, 8 if d is steady1 else -14), ha="center")
        off, ha = ((-22, 4), "right") if d is steady1 else ((12, -2), "left")
        bx.annotate(name, (xs[-1], d[xs[-1]]), color=INK2, fontsize=10,
                    textcoords="offset points", xytext=off, ha=ha, va="center")
    bx.set_yscale("log")
    bx.set_xlim(5, 92)
    bx.set_ylim(4, 900)
    bx.set_xticks(a.chi)
    bx.set_xlabel("χ", color=INK2, fontsize=10)
    bx.set_ylabel("seconds per step, gates + BP (mean of steps 26–40)", color=INK2, fontsize=10)
    bx.set_title("Speed: time per step once the lattice is filled", color=INK, fontsize=12, loc="left", pad=10)

    fig.suptitle("11×11 lattice, kick model, cutoff 1e-3, two MI100 (2GPU split) and one MI100 (1GPU)",
                 color=INK2, fontsize=10, x=0.125, ha="left", y=0.995)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
