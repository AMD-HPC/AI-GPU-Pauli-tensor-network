#!/usr/bin/env python3
"""
plot_timing_5x5x15.py — per-step wall time for the 5x5x15 k=3 payoff run (chi=17).

Usage:
    python3 scripts/plot_timing_5x5x15.py

Input:  logs/zslab_5x5x15_k3_chi17_c188.log
Output: figs/timing_5x5x15.png
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG  = os.path.join(REPO, "logs", "zslab_5x5x15_k3_chi17_c188.log")

steps, times, chis = [], [], []
chi_map = {}
with open(LOG) as f:
    for line in f:
        m = re.match(r"TIME\s+(\d+)\s+.*total\s+([\d.]+)", line)
        if m:
            steps.append(int(m.group(1)))
            times.append(float(m.group(2)))
        m2 = re.match(r"CHISTAT\s+(\d+)\s+min\s+\d+\s+mean\s+[\d.]+\s+max\s+(\d+)", line)
        if m2:
            chi_map[int(m2.group(1))] = int(m2.group(2))

BLUE = "#257de0"

fig, ax1 = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor("white")

ax1.plot(steps, times, color=BLUE, lw=2.5, marker="o", ms=5,
         mec="white", mew=1.2, zorder=3)

ax1.set_xlabel("Cycle (step)", fontsize=10)
ax1.set_ylabel("Wall time  (s / step)", fontsize=10)
ax1.tick_params(axis="y")
ax1.set_title("5×5×15 per-step time  (χ=17, 3 cards)", fontsize=11, pad=8)
ax1.set_xlim(0.5, max(steps) + 0.5)
ax1.set_ylim(bottom=0)
ax1.grid(color="#eeeeee", lw=0.8, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.tick_params(labelsize=9)


fig.tight_layout()
out = os.path.join(REPO, "figs", "timing_5x5x15.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
