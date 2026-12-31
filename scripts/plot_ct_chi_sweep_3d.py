#!/usr/bin/env python3
"""
plot_ct_chi_sweep_3d.py — C(t) autocorrelation vs Trotter step for chi=10,12,14,17
on the 5x5x15 cubic lattice (3-GPU z-slab run).

Shows chi-convergence: truncation wall at chi=10, slow decay at chi=14/17.

Usage:  python3 scripts/plot_ct_chi_sweep_3d.py
Output: figs/ct_chi_sweep_5x5x15.png
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(REPO, "logs")
FIGS = os.path.join(REPO, "figs")
os.makedirs(FIGS, exist_ok=True)

RUNS = [
    (10, "logs/zslab_5x5x15_k3_chi10_c188.log", "#4477aa"),
    (12, "logs/zslab_5x5x15_k3_chi12_c188.log", "#66aadd"),
    (14, "logs/zslab_5x5x15_k3_chi14_c188.log", "#ee8833"),
    (17, "logs/zslab_5x5x15_k3_chi17_cut1e-10_gram64_c188.log", "#cc3311"),
]

CT1_EXACT = -0.895581  # cos(0.9 pi) cos(0.1)^12, exact for a 6-neighbour site


def parse_ct(path):
    steps, vals = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("C_NL"):
                p = line.split()
                steps.append(int(p[1]))
                vals.append(float(p[2]))
    return np.array(steps), np.array(vals)


fig, ax = plt.subplots(figsize=(7, 4.5))

for chi, relpath, color in RUNS:
    path = os.path.join(REPO, relpath)
    t, ct = parse_ct(path)
    ax.plot(t, np.abs(ct), "o-", color=color, lw=1.6, ms=4,
            label=rf"$\chi={chi}$")

# exact anchor
ax.axhline(abs(CT1_EXACT), color="gray", lw=0.8, ls="--", alpha=0.6,
           label=r"$|C(1)|$ exact")

ax.set_xlabel("Trotter step $t$", fontsize=12)
ax.set_ylabel(r"$|C(t)|$", fontsize=12)
ax.set_title(r"$5\times5\times15$ cubic lattice, $Z$-slab (three 32 GB GPUs)", fontsize=11)
ax.legend(fontsize=10, framealpha=0.9)
ax.set_xlim(1, 15)
ax.set_ylim(0, 1.05)
ax.grid(True, lw=0.4, alpha=0.5)

plt.tight_layout()
out = os.path.join(FIGS, "ct_chi_sweep_5x5x15.png")
plt.savefig(out, dpi=150)
print(f"Saved {out}")
