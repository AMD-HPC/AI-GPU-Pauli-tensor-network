#!/usr/bin/env python3
"""Plot 2GPU C(t) against 1GPU C(t): old calculation, fixed calculation, and the error.

Top:    sign-corrected C(t) = (-1)^t * C(t). It is positive when C(t) has the right
        sign (odd steps negative, even steps positive) and negative when it is wrong.
Bottom: |C_2GPU - C_1GPU| per step, log scale.

Usage (from the repo root):
  python3 -I scripts/plot_ct_2gpu_fix.py --out logs/long40/ct_2gpu_fix.png
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
FLOOR = 5e-7  # differences of 0 at the 1e-6 print resolution are drawn here


def c_1gpu(path):
    d = {}
    for line in open(path):
        m = re.match(r"STEP (\d+)\s+C_nl (\S+)", line)
        if m:
            d[int(m[1])] = float(m[2])
    return d


def c_2gpu(path):
    d = {}
    for line in open(path):
        if line.startswith("C_NL "):
            p = line.split()
            d[int(p[1])] = float(p[2])
    return d


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref1", default="logs/long40/1gpu_chi40_s40.log", help="1GPU, chi=40, 40 cycles")
    ap.add_argument("--new2", default="logs/long40/2gpu_chi40_s40.log", help="2GPU, fixed C(t), same run")
    ap.add_argument("--old2", default="logs/clean2gpu/B_2gpu_chi40_s12.log", help="2GPU, old C(t)")
    ap.add_argument("--fix1", default="logs/long40/fixed/1gpu_chi40_s40.log", help="1GPU after the QR race fix")
    ap.add_argument("--fix2", default="logs/long40/fixed/2gpu_chi40_s40.log", help="2GPU after the QR race fix")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    c1, cn, co = c_1gpu(a.ref1), c_2gpu(a.new2), c_2gpu(a.old2)
    have_fix = os.path.exists(a.fix1) and os.path.exists(a.fix2)
    f1, f2 = (c_1gpu(a.fix1), c_2gpu(a.fix2)) if have_fix else ({}, {})

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 8.2), facecolor=SURFACE,
                                 gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.42})

    # ── top: sign-corrected C(t) ────────────────────────────────────────────
    style(ax)
    sc = lambda d: ([t for t in sorted(d)], [(-1) ** t * d[t] for t in sorted(d)])
    t1, y1 = sc(c1)
    tn, yn = sc(cn)
    to, yo = sc(co)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.plot(t1, y1, color=BLUE, linewidth=2, label="1GPU")
    ax.plot(tn, yn, linestyle="none", marker="o", markersize=5.5, markerfacecolor=ORANGE,
            markeredgecolor=SURFACE, markeredgewidth=1, label="2GPU, fixed C(t)")
    ax.plot(to, yo, color=AQUA, linewidth=2, linestyle=(0, (4, 2)), marker="s", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1, label="2GPU, old C(t) (12 steps)")
    ax.annotate("1GPU and fixed 2GPU overlap", xy=(22, y1[t1.index(22)]), xytext=(23.5, 0.42),
                color=INK2, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.annotate("old 2GPU C(t): wrong sign\nfrom step 9", xy=(9, yo[to.index(9)]), xytext=(11.2, -0.33),
                color=INK2, fontsize=9, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_xlim(0.5, 40.5)
    ax.set_ylim(-0.45, 1.0)
    ax.set_xlabel("Trotter step", color=INK2, fontsize=10)
    ax.set_ylabel("(−1)^t · C(t)   (positive = correct sign)", color=INK2, fontsize=10)
    ax.set_title("Fixed 2GPU C(t) follows 1GPU for all 40 steps; the old calculation broke at step 9",
                 color=INK, fontsize=12, loc="left", pad=10)
    leg = ax.legend(loc="upper right", frameon=False, fontsize=9)
    for txt in leg.get_texts():
        txt.set_color(INK2)

    # ── bottom: |C_2GPU − C_1GPU| ───────────────────────────────────────────
    style(bx)
    def err(c2, ref):
        ts = [t for t in sorted(c2) if t in ref]
        return ts, [max(abs(c2[t] - ref[t]), FLOOR) for t in ts]
    te, ye = err(co, c1)
    bx.plot(te, ye, color=AQUA, linewidth=2, linestyle=(0, (4, 2)), marker="s", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1, label="old C(t)")
    te, ye = err(cn, c1)
    bx.plot(te, ye, color=ORANGE, linewidth=2, marker="o", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1, label="fixed C(t), before QR race fix")
    if have_fix and f2:
        te, ye = err(f2, f1)
        bx.plot(te, ye, color=YELLOW, linewidth=2, marker="D", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1,
                label=f"fixed C(t), after QR race fix ({len(te)} steps so far)" if len(te) < 40
                else "fixed C(t), after QR race fix")
    bx.axhline(1e-6, color=MUTED, linewidth=0.8, linestyle=":")
    bx.text(40.4, 1.15e-6, "print resolution 1e-6", color=MUTED, fontsize=8, ha="right", va="bottom")
    if 13 in cn and 13 in c1:
        bx.annotate("step 13: the 1GPU reference\nhit the QR race", xy=(13, abs(cn[13] - c1[13])),
                    xytext=(15.5, 3e-3), color=INK2, fontsize=9, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    bx.set_yscale("log")
    bx.set_xlim(0.5, 40.5)
    bx.set_ylim(3e-7, 2)
    bx.set_xlabel("Trotter step", color=INK2, fontsize=10)
    bx.set_ylabel("|C 2GPU − C 1GPU|", color=INK2, fontsize=10)
    bx.set_title("Difference from 1GPU (χ=40; zero differences drawn at 5e-7)",
                 color=INK, fontsize=12, loc="left", pad=10)
    leg = bx.legend(loc="upper right", frameon=False, fontsize=9)
    for txt in leg.get_texts():
        txt.set_color(INK2)

    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
