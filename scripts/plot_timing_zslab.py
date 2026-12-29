#!/usr/bin/env python3
"""
plot_timing_zslab.py — per-step wall time for 1/2/3-card z-slab runs.

Usage:
    python3 scripts/plot_timing_zslab.py [LOG]

LOG defaults to logs/timing_5x5x9_chi14.log (k=1, k=2, k=3 concatenated).
Output: figs/timing_5x5x9_chi14.png
"""
import sys, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG  = sys.argv[1] if len(sys.argv) > 1 else \
       os.path.join(REPO, "logs", "timing_5x5x9_chi14.log")

# ── parse log: split on === k=N === banners ───────────────────────────────────
sections = {}   # label -> {step: total_s}
label = None
with open(LOG) as f:
    for line in f:
        m = re.match(r"=== (k=\d+ \(\d+ cards?\)) ===", line)
        if m:
            label = m.group(1)
            sections[label] = {}
            continue
        m = re.match(r"TIME\s+(\d+)\s+.*total\s+([\d.]+)", line)
        if m and label:
            sections[label][int(m.group(1))] = float(m.group(2))

# ── figure ────────────────────────────────────────────────────────────────────
BLUE   = "#257de0"
ORANGE = "#f47230"
AQUA   = "#00b894"
COLORS = [BLUE, ORANGE, AQUA]
MARKS  = ["o", "s", "^"]

fig, ax = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor("white")

for (lbl, data), color, mk in zip(sections.items(), COLORS, MARKS):
    steps = sorted(data)
    times = [data[s] for s in steps]
    ax.plot(steps, times, color=color, lw=2, marker=mk, ms=5,
            mec="white", mew=1, label=lbl)

ax.set_xlabel("Cycle (step)", fontsize=10)
ax.set_ylabel("Wall time  (s / step)", fontsize=10)
ax.set_title("5×5×9 per-step time  (χ=14)", fontsize=11, pad=8)
ax.legend(fontsize=9, framealpha=0.9)
ax.grid(color="#eeeeee", lw=0.8, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=9)
ax.set_xlim(0.5, max(max(d) for d in sections.values()) + 0.5)
ax.set_ylim(bottom=0)

fig.tight_layout()
out = os.path.join(REPO, "figs", "timing_5x5x9_chi14.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"wrote {out}")
