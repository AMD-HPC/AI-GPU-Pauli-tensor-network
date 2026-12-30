#!/usr/bin/env python3
"""
plot_timing_ct_5x5x15.py — two-panel figure for 5x5x15 k=3 payoff run:
  top:    gate time and BP time per step  (s/step)
  bottom: C(t) autocorrelation

Usage:  python3 scripts/plot_timing_ct_5x5x15.py
Input:  logs/zslab_5x5x15_k3_chi17_c188.log
Output: figs/timing_ct_5x5x15.png
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG  = os.path.join(REPO, "logs", "zslab_5x5x15_k3_chi17_c188.log")

steps, gates, bp, ct = [], [], [], []
with open(LOG) as f:
    for line in f:
        m = re.match(r"TIME\s+(\d+)\s+gates\s+([\d.]+)\s+ct_bp\s+([\d.]+)\s+total\s+([\d.]+)", line)
        if m:
            s, g, b, tot = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
            steps.append(s); gates.append(g); bp.append(tot - g)
        m2 = re.match(r"C_NL\s+(\d+)\s+([+-][\d.]+)", line)
        if m2:
            ct.append((int(m2.group(1)), float(m2.group(2))))

ct_steps = [x[0] for x in ct]
ct_vals  = [x[1] for x in ct]

BLUE   = "#257de0"
ORANGE = "#f47230"
GRAY   = "#444444"

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True,
                                gridspec_kw={"height_ratios": [1.4, 1]})
fig.patch.set_facecolor("white")

# ── top: timing ───────────────────────────────────────────────────────────────
ax1.plot(steps, gates, color=BLUE,   lw=2, marker="o", ms=4,
         mec="white", mew=1, label="Gates")
ax1.plot(steps, bp,    color=ORANGE, lw=2, marker="s", ms=4,
         mec="white", mew=1, label="BP")
ax1.set_ylabel("Wall time  (s / step)", fontsize=10)
ax1.legend(fontsize=9, framealpha=0.9, loc="center right")
ax1.grid(color="#eeeeee", lw=0.8, zorder=0)
ax1.spines[["top", "right"]].set_visible(False)
ax1.tick_params(labelsize=9)
ax1.set_title("5×5×15  (χ=17, 3 cards)", fontsize=11, pad=8)
ax1.set_ylim(bottom=0)

# ── bottom: C(t) ──────────────────────────────────────────────────────────────
ax2.axhline(0, color="#cccccc", lw=0.8, zorder=0)
ax2.plot(ct_steps, ct_vals, color=GRAY, lw=2, marker="o", ms=4,
         mec="white", mew=1)
ax2.set_xlabel("Cycle (step)", fontsize=10)
ax2.set_ylabel("C(t)", fontsize=10)
ax2.grid(color="#eeeeee", lw=0.8, zorder=0)
ax2.spines[["top", "right"]].set_visible(False)
ax2.tick_params(labelsize=9)
ax2.set_xlim(0.5, max(steps) + 0.5)

fig.tight_layout(h_pad=0.6)
out = os.path.join(REPO, "figs", "timing_ct_5x5x15.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
