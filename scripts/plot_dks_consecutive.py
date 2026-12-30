#!/usr/bin/env python3
"""
plot_dks_consecutive.py — d_KS( n(v,t), n(v,t+1) ) for the 5x5x15 payoff run.

Shows how fast the Pauli-weight distribution changes step to step.
Large early (wavefront expanding), decaying as the state slows down.

Usage:  python3 scripts/plot_dks_consecutive.py
Input:  logs/zslab_5x5x15_k3_chi17_c188.log
Output: figs/dks_consecutive_5x5x15.png
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from cubic_nvt_compare import parse, cdf_distances

LOG = os.path.join(REPO, "logs", "zslab_5x5x15_k3_chi17_c188.log")
steps, nz = parse(LOG, nx=5, ny=5)

ts, dks = [], []
for t in sorted(steps)[:-1]:
    if t + 1 not in steps:
        continue
    d = cdf_distances(steps[t], steps[t + 1], nx=5, ny=5, nz_lo=nz)
    ts.append(t)
    dks.append(d["dKS"])
    print(f"  t={t}→{t+1}  d_KS={d['dKS']:.4f}")

BLUE = "#257de0"

fig, ax = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor("white")

ax.plot(ts, dks, color=BLUE, lw=2.5, marker="o", ms=5,
        mec="white", mew=1.2, zorder=3)

ax.set_xlabel("Cycle  t  →  t+1", fontsize=10)
ax.set_ylabel("$d_{KS}\\,( n(v,t),\\; n(v,t{+}1) )$", fontsize=10)
ax.set_title("5×5×15  consecutive-step KS distance  (χ=17, 3 cards)", fontsize=11, pad=8)
ax.set_xlim(min(ts) - 0.3, max(ts) + 0.3)
ax.set_ylim(bottom=0)
ax.grid(color="#eeeeee", lw=0.8, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=9)

fig.tight_layout()
out = os.path.join(REPO, "figs", "dks_consecutive_5x5x15.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
