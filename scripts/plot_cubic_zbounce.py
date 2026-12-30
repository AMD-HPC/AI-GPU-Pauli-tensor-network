#!/usr/bin/env python3
"""
plot_cubic_zbounce.py — visualise the z-boundary bounce in n(v,t) by comparing two
cubic runs of equal cross-section and different height (5x5x6 vs 5x5x9).

Top:    CDF-family distances (distances paper, 3D generalisation) between the two maps
        over their shared box, per step — flat-zero until the wave hits the wall, then rising.
Bottom: n(v,t) along the source z-column, both heights overlaid — identical until z reaches
        the shorter cube's wall (z=5), where 5x5x6 reflects and 5x5x9 lets the wave pass on.

Usage:
  python3 -I scripts/plot_cubic_zbounce.py LOG_A NX NY LOG_B [--out=fig.png] [--center=31]

Reuses cubic_nvt_compare.{parse,coord,cdf_distances}. Colours are Okabe-Ito (CVD-safe).
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubic_nvt_compare as C  # noqa: E402

OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
      "green": "#009E73", "vermillion": "#D55E00", "blue": "#0072B2", "purple": "#CC79A7"}


def read_chi(path):
    for line in open(path, errors="replace"):
        m = re.search(r"\bchi=(\d+)", line)
        if m:
            return int(m.group(1))
    return None


def main():
    pos = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = dict((x[2:].split("=", 1) + [True])[:2] for x in sys.argv[1:] if x.startswith("--"))
    logA, nx, ny, logB = pos[0], int(pos[1]), int(pos[2]), pos[3]
    out = opt.get("out", "/tmp/fig_cubic_zbounce.png")
    cx, cy, _ = C.coord(int(opt.get("center", 31)), nx, ny)

    A, nzA = C.parse(logA, nx, ny)
    B, nzB = C.parse(logB, nx, ny)
    nz_lo = min(nzA, nzB)
    steps = sorted(set(A) & set(B))

    # --- distances per step over the shared box ---
    series = {k: [] for k in ("dKS", "dKSL", "dtv", "dH")}
    for t in steps:
        d = C.cdf_distances(A[t], B[t], nx, ny, nz_lo)
        for k in series:
            series[k].append(d[k] if d[k] > 0 else float("nan"))  # 0 -> nan (identical, off log)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 8.4))

    meas = [("dKS", r"$d_\mathrm{KS}$ (3D orthant CDF)", OI["vermillion"], "o"),
            ("dKSL", r"$d_\mathrm{KSL}$ (level $x{+}y{+}z$)", OI["blue"], "s"),
            ("dtv", r"$d_\mathrm{tv}$", OI["green"], "^"),
            ("dH", r"$d_\mathrm{H}$ (Hellinger)", OI["orange"], "D")]
    for k, lbl, col, mk in meas:
        ax1.semilogy(steps, series[k], color=col, marker=mk, ms=5, lw=1.6, label=lbl)
    bounce = (nz_lo - 1) - 1  # source at z=1 -> far wall z=nz_lo-1 reached after (nz_lo-2) hops
    ax1.axvline(bounce, color=OI["black"], lw=1.0, ls=":", alpha=0.6)
    ax1.text(bounce + 0.1, ax1.get_ylim()[0] * 3, "wavefront reaches\nthe z=%d wall" % (nz_lo - 1),
             fontsize=8, va="bottom")
    ax1.text(0.02, 0.97, "steps 1-2: maps identical ($d=0$)", fontsize=8,
             ha="left", va="top", color="#444", transform=ax1.transAxes)
    ax1.set_xlabel("Trotter step $t$")
    ax1.set_ylabel("distance between the two maps")
    chi = read_chi(logA)
    ax1.set_title("n(v,t) distribution distance:  5x5x6 vs 5x5x9  (shared box%s)"
                  % (f", $\\chi={chi}$" if chi else ""))
    ax1.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax1.grid(True, which="both", lw=0.3, alpha=0.5)

    # --- z-profile through the source column, both heights overlaid ---
    prof_steps = [s for s in (3, 5, 7) if s in A and s in B]
    pcol = [OI["sky"], OI["purple"], OI["black"]]
    for s, col in zip(prof_steps, pcol):
        zsA = range(nzA); nA = [A[s][z*nx*ny + cy*nx + cx] for z in zsA]
        zsB = range(nzB); nB = [B[s][z*nx*ny + cy*nx + cx] for z in zsB]
        ax2.semilogy(list(zsA), nA, color=col, ls="-", marker="o", ms=5, lw=1.6, label=f"5x5x6, t={s}")
        ax2.semilogy(list(zsB), nB, color=col, ls="--", marker="x", ms=6, lw=1.3, label=f"5x5x9, t={s}")
    ax2.axvline(nz_lo - 1, color=OI["vermillion"], lw=1.2, ls=":", alpha=0.8)
    ax2.text(nz_lo - 1 - 0.12, ax2.get_ylim()[0] * 4, "5x5x6 wall", rotation=90,
             fontsize=8, ha="right", va="bottom", color=OI["vermillion"])
    ax2.set_xlabel("z (layer), source column x=%d y=%d" % (cx, cy))
    ax2.set_ylabel("n(v,t) on the column")
    ax2.set_title("z-profile (source column): solid 5x5x6, dashed 5x5x9")
    ax2.legend(fontsize=7, ncol=3, loc="lower left", framealpha=0.9)
    ax2.grid(True, which="both", lw=0.3, alpha=0.5)

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
