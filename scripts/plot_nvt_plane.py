#!/usr/bin/env python3
"""
plot_nvt_plane.py — n(x,y,z=Z0,t) receiver-plane snapshots.

Shows a fixed z-plane at selected time steps: watch the wavefront
arrive from the center and spread across x,y.

Usage:  python3 scripts/plot_nvt_plane.py [--z Z0] [--steps t1,t2,...]
Defaults: z=4, steps=2,6,8,10,12,14
Input:  logs/zslab_5x5x15_k3_chi17_c188.log
Output: figs/nvt_plane_z{Z0}.png
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from cubic_nvt_compare import parse

ap = argparse.ArgumentParser()
ap.add_argument("--z",     type=int, default=4)
ap.add_argument("--steps", type=str, default="2,6,8,10,12,14")
args = ap.parse_args()

Z0     = args.z
TSTEPS = [int(x) for x in args.steps.split(",")]
NX, NY, NZ = 5, 5, 15

LOG = os.path.join(REPO, "logs", "zslab_5x5x15_k3_chi17_c188.log")
steps, nz = parse(LOG, nx=NX, ny=NY)

def plane(vals, z):
    """Extract the NX×NY slice at fixed z as a 2D array [y,x]."""
    base = z * NX * NY
    return np.array([[vals[base + y*NX + x] for x in range(NX)]
                     for y in range(NY)])

panels = [(t, plane(steps[t], Z0)) for t in TSTEPS if t in steps]

ncols = 3
nrows = (len(panels) + ncols - 1) // ncols

# global colour scale: share across all panels (linear)
vmax = max(p.max() for _, p in panels)
vmin = 0.0

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 2.4 + 0.5),
                         gridspec_kw={"hspace": 0.45, "wspace": 0.35})
axes = np.array(axes).reshape(nrows, ncols)

im = None
for idx, (t, data) in enumerate(panels):
    ax = axes[idx // ncols, idx % ncols]
    im = ax.imshow(data, origin="lower", aspect="equal",
                   vmin=vmin, vmax=vmax, cmap="Blues",
                   extent=[-0.5, NX-0.5, -0.5, NY-0.5])
    ax.set_title(f"t = {t}", fontsize=10)
    ax.set_xlabel("x", fontsize=8); ax.set_ylabel("y", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.plot(2, 2, "r+", ms=8, mew=1.5)

for idx in range(len(panels), nrows * ncols):
    axes[idx // ncols, idx % ncols].set_visible(False)

fig.suptitle(f"n(x, y, z={Z0}, t)  —  5×5×15, χ=17, 3 cards", fontsize=11)
cbar = fig.colorbar(im, ax=axes, shrink=0.55, pad=0.04, label="n(v,t)")
out = os.path.join(REPO, "figs", f"nvt_plane_z{Z0}.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
