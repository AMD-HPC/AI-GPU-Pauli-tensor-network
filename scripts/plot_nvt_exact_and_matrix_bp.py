#!/usr/bin/env python3
"""Mean of the Pauli-weight map against the step, for the estimators of n(v,t).

Left: ladder 2x41 at chi=10, where both networks can be contracted exactly
  (scripts/exact_ladder_nvt.py): the program's BP on the squared network (diagonal
  messages), the exact contraction of the squared network, the exact contraction of the
  double layer (the true value), and the program's BP on the double layer (NV_FULL=1,
  matrix messages).
Right: 21x21 at chi=20, source at the center, where no exact contraction exists: the two
  BPs of the program, and the matrix-message BP recomputed offline in double precision from
  the saved tensors (scripts/nvt_matrix_bp.py), every third step.

Run from the repo root:  python3 scripts/plot_nvt_exact_and_matrix_bp.py [out.png]
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/normbp/"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def program(fname):
    out = {}
    for line in open(R + fname, errors="replace"):
        if line.startswith("PAULI_NLOC "):
            q = line.split()
            out[int(q[1])] = sum(float(x) for x in q[2:]) / (len(q) - 2)
    return out


def exact(fname):
    """columns of exact_ladder_nvt.py: step, BP, A (squared), B (double layer)."""
    a, b = {}, {}
    for line in open(R + fname):
        q = line.split()
        if q and q[0].isdigit():
            a[int(q[0])], b[int(q[0])] = float(q[2]), float(q[3])
    return a, b


def offline(fname):
    out = {}
    if not os.path.exists(R + fname):
        return out
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if q and q[0].isdigit():
            out[int(q[0])] = float(q[2])
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_yscale("log")
    ax.set_xlabel("step", color=INK2, fontsize=10)


def line(ax, d, color, label, **kw):
    t = sorted(d)
    ax.plot(t, [d[k] for k in t], color=color, linewidth=2, label=label, **kw)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "papers/review/figs/nvt_exact_and_matrix_bp.png"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), facecolor=SURFACE, sharey=True)

    A, B = exact("exact_ladder_chi10_steps1_80.txt")
    style(a1)
    line(a1, A, ORANGE, "diagonal approximation, exact", linestyle=(0, (4, 2)))
    line(a1, program("ladder_2x41_chi10_dump.log"), BLUE, r"$\chi$ BP (diagonal approximation), with restart")
    line(a1, program("strip_2x41_chi10_chi_keep.log"), BLUE, r"$\chi$ BP, messages kept", linestyle=(0, (2, 1.2)))
    line(a1, program("ladder_2x41_chi10_full.log"), GREEN, r"$\chi\times\chi$ BP (double layer)")
    line(a1, B, INK, "double layer, exact", linestyle=(0, (1, 1.5)))
    a1.set_ylabel("mean of $n(v,t)$ over the sites", color=INK2, fontsize=10)
    a1.set_title("Ladder $2\\times41$, $\\chi=10$", color=INK, fontsize=11, loc="left")
    a1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    style(a2)
    line(a2, program("21x21_k1_chi20_c10_10_dump.log"), BLUE, r"$\chi$ BP (diagonal approximation), with restart")
    line(a2, program("21x21_k1_chi20_c10_10_chi_keep.log"), BLUE, r"$\chi$ BP, messages kept", linestyle=(0, (2, 1.2)))
    line(a2, program("21x21_k1_chi20_c10_10_full.log"), GREEN, r"$\chi\times\chi$ BP (double layer)")
    off = offline("21x21_chi20_c10_10_matrix_bp.txt")              # steps 1-36, one message at a time
    off.update(offline("21x21_chi20_c10_10_matrix_bp_warm.txt"))   # steps 30-56, batched, to 1e-10
    if off:
        t = sorted(off)[::3]
        a2.plot(t, [off[k] for k in t], linestyle="none", marker="o", markersize=5, markerfacecolor=SURFACE,
                markeredgecolor=INK, markeredgewidth=1.2, label=r"$\chi\times\chi$ BP, recomputed offline")
    a2.set_title("$21\\times21$, $\\chi=20$, source at the center", color=INK, fontsize=11, loc="left")
    a2.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
