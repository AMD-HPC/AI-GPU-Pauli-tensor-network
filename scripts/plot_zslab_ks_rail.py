#!/usr/bin/env python3
"""
plot_zslab_ks_rail.py — KS-distance rail: d_KS(multi-GPU n(v,t), 1-GPU golden)
at each step, for k=2 and k=3 harden runs.

Smooth, small d_KS across all steps = the split reproduces the same physics
as the single-GPU reference.

Usage:
    python3 scripts/plot_zslab_ks_rail.py

Inputs (hard-coded; all committed):
  logs/zslab_k2_chi18_harden.log   -- 2-GPU 5x5x6 chi=18
  logs/golden_1gpu/5x5x6_chi18_nl.log
  logs/zslab_k3_chi17_harden.log   -- 3-GPU 5x5x9 chi=17 (NV_KEEP)
  logs/golden_1gpu/bpfix/5x5x9_chi17_keep.log

Output: figs/zslab_ks_rail.png
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from cubic_nvt_compare import parse, cdf_distances  # reuse existing code

# ── parse ─────────────────────────────────────────────────────────────────────
def ks_rail(log_split, log_golden, nx, ny, nz):
    split,  _  = parse(log_split,  nx, ny)
    golden, _  = parse(log_golden, nx, ny)
    steps  = sorted(set(split) & set(golden))
    result = []
    for t in steps:
        d = cdf_distances(split[t], golden[t], nx, ny, nz)
        result.append((t, d["dKS"], d["dKSL"]))
    return result

r2 = ks_rail(
    os.path.join(REPO, "logs", "zslab_k2_chi18_harden.log"),
    os.path.join(REPO, "logs", "golden_1gpu", "5x5x6_chi18_nl.log"),
    nx=5, ny=5, nz=6)

r3 = ks_rail(
    os.path.join(REPO, "logs", "zslab_k3_chi17_harden.log"),
    os.path.join(REPO, "logs", "golden_1gpu", "bpfix", "5x5x9_chi17_keep.log"),
    nx=5, ny=5, nz=9)

# ── plot ──────────────────────────────────────────────────────────────────────
BLUE   = "#257de0"
ORANGE = "#f47230"

fig, ax = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor("white")

t2, ks2, _ = zip(*r2)
t3, ks3, _ = zip(*r3)

ax.plot(t2, ks2, color=BLUE,   lw=2, marker="o", ms=5, mec="white", mew=1,
        label="k=2, 2 cards  (5×5×6, χ=18)")
ax.plot(t3, ks3, color=ORANGE, lw=2, marker="s", ms=5, mec="white", mew=1,
        label="k=3, 3 cards  (5×5×9, χ=17)")

ax.set_xlabel("Cycle (step)", fontsize=10)
ax.set_ylabel("$d_{KS}$  (multi-GPU vs 1-GPU golden)", fontsize=10)
ax.set_title("z-slab split: KS rail  (n(v,t) vs 1-GPU reference)", fontsize=11, pad=8)
ax.set_yscale("log")
ax.legend(fontsize=9, framealpha=0.9)
ax.grid(color="#eeeeee", lw=0.8, zorder=0, which="both")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=9)

fig.tight_layout()
out = os.path.join(REPO, "figs", "zslab_ks_rail.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
