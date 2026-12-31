#!/usr/bin/env python3
"""
plot_nvt_plane_ct.py — combined figure:
  top:    n(x,y,z=Z0,t) receiver-plane snapshots (2×3 grid)
  bottom: C(t) autocorrelation with selected steps marked

Usage:  python3 scripts/plot_nvt_plane_ct.py [--z Z0] [--steps t1,t2,...]
Defaults: z=4, steps=2,6,8,10,12,14
Input:  logs/zslab_5x5x15_k3_chi17_cut1e-10_gram64_c188.log
Output: figs/nvt_plane_z{Z0}_ct.png
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from cubic_nvt_compare import parse

ap = argparse.ArgumentParser()
ap.add_argument("--z",     type=int, default=4)
ap.add_argument("--steps", type=str, default="2,6,8,10,12,14")
args = ap.parse_args()

Z0     = args.z
TSTEPS = [int(x) for x in args.steps.split(",")]
NX, NY = 5, 5

LOG = os.path.join(REPO, "logs", "zslab_5x5x15_k3_chi17_cut1e-10_gram64_c188.log")
nvt, nz = parse(LOG, nx=NX, ny=NY)

ct = {}
with open(LOG) as f:
    for line in f:
        m = re.match(r"C_NL\s+(\d+)\s+([+-][\d.]+)", line)
        if m:
            ct[int(m.group(1))] = float(m.group(2))

def plane(vals, z):
    base = z * NX * NY
    return np.array([[vals[base + y*NX + x] for x in range(NX)]
                     for y in range(NY)])

panels = [(t, plane(nvt[t], Z0)) for t in TSTEPS if t in nvt]
vmax   = max(p.max() for _, p in panels)

BLUE   = "#257de0"
GRAY   = "#444444"
MARK   = "#e84040"          # red for selected steps on C(t)
NCOLS  = 3
NROWS  = (len(panels) + NCOLS - 1) // NCOLS

fig = plt.figure(figsize=(NCOLS * 2.6, NROWS * 2.4 + 2.6))
fig.patch.set_facecolor("white")

gs = gridspec.GridSpec(NROWS + 1, NCOLS,
                       figure=fig,
                       height_ratios=[1]*NROWS + [1.1],
                       hspace=0.52, wspace=0.35)

# ── top: heatmap panels ───────────────────────────────────────────────────────
im = None
for idx, (t, data) in enumerate(panels):
    ax = fig.add_subplot(gs[idx // NCOLS, idx % NCOLS])
    im = ax.imshow(data, origin="lower", aspect="equal",
                   vmin=0, vmax=vmax, cmap="Blues",
                   extent=[-0.5, NX-0.5, -0.5, NY-0.5])
    ax.set_title(f"t = {t}", fontsize=10)
    ax.set_xlabel("x", fontsize=8)
    ax.set_ylabel("y", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.plot(2, 2, "r+", ms=8, mew=1.5)

fig.colorbar(im, ax=[fig.axes[i] for i in range(len(panels))],
             shrink=0.55, pad=0.04, label="n(v,t)")

fig.text(0.5, 0.995,
         f"n(x, y, z={Z0}, t)  —  5×5×15, χ=17, 3 cards",
         ha="center", va="top", fontsize=11)

# ── bottom: C(t) full-width ───────────────────────────────────────────────────
ax_ct = fig.add_subplot(gs[NROWS, :])
ct_steps = sorted(ct)
ct_vals  = [ct[s] for s in ct_steps]

ax_ct.axhline(0, color="#cccccc", lw=0.8, zorder=0)
ax_ct.plot(ct_steps, ct_vals, color=GRAY, lw=2, marker="o", ms=3,
           mec="white", mew=0.8, zorder=2)

# mark selected steps
for t in TSTEPS:
    if t in ct:
        ax_ct.plot(t, ct[t], "o", color=MARK, ms=7, zorder=3)

ax_ct.set_xlabel("Cycle (step)", fontsize=10)
ax_ct.set_ylabel("C(t)", fontsize=10)
ax_ct.grid(color="#eeeeee", lw=0.8, zorder=0)
ax_ct.spines[["top", "right"]].set_visible(False)
ax_ct.tick_params(labelsize=9)
ax_ct.set_xlim(0.5, max(ct_steps) + 0.5)

fig.savefig(
    os.path.join(REPO, "figs", f"nvt_plane_z{Z0}_ct.png"),
    dpi=150, bbox_inches="tight")
print(f"wrote figs/nvt_plane_z{Z0}_ct.png")
