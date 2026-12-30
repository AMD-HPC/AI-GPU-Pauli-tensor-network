#!/usr/bin/env python3
"""
plot_pvalue_boundary_3d.py — d_KS indistinguishability boundary (5% p-value)
as a function of shot count N, for chi→chi'=17 pairs on 5×5×15 cubic lattice.

The 5% threshold curve d_KS^{5%}(N) = A/sqrt(N) is calibrated from the
resampling test (model=one, N=1000, null 95% = 5.80e-02):
    A = 5.80e-02 × sqrt(1000) ≈ 1.834

Exact d_KS values come from nvt_resample (shape-normalised, model from
distances paper). Pairs plotted at steps t=5, 10, 15.

A chi pair is distinguishable at significance level 5% when its horizontal
line is ABOVE the threshold curve (grey shaded region = indistinguishable).

Usage:  python3 scripts/plot_pvalue_boundary_3d.py
Output: figs/pvalue_boundary_3d.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(REPO, "figs")
os.makedirs(FIGS, exist_ok=True)

# ── Threshold calibration (model=one, 375 sites, N=1000 anchor) ──────────────
# From nvt_resample: N=1000 → null 95% = 5.80e-02
# Scales as 1/sqrt(N) (verified: N=1e6 → 1.81e-03, matches 5.80e-02/sqrt(1000))
THRESHOLD_A = 5.80e-02 * np.sqrt(1000)   # ≈ 1.834

def threshold_5pct(N):
    return THRESHOLD_A / np.sqrt(N)

# ── Exact d_KS values from nvt_resample (shape-normalised, model=one) ────────
# Format: {(chi, step): d_KS}
exact_ks = {
    (10,  5): 3.92e-02,
    (12,  5): 2.54e-02,
    (14,  5): 1.33e-02,
    (10, 10): 5.14e-02,
    (12, 10): 3.35e-02,
    (14, 10): 1.62e-02,
    (10, 15): 7.66e-02,
    (12, 15): 4.46e-02,
    (14, 15): 1.93e-02,
}

CHIS   = [10, 12, 14]
STEPS  = [5, 10, 15]
COLORS = {10: "#4477aa", 12: "#66aadd", 14: "#ee8833"}
LSTYLE = {5: ":", 10: "--", 15: "-"}

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))

N_arr = np.logspace(2, 7, 300)
thr   = threshold_5pct(N_arr)

ax.fill_between(N_arr, 0, thr, alpha=0.12, color="gray", label="indistinguishable (5%)")
ax.plot(N_arr, thr, "-", color="gray", lw=1.5, label=r"$d_\mathrm{KS}^{5\%}(N)$")

for chi in CHIS:
    for step in STEPS:
        d = exact_ks[(chi, step)]
        # Mark N* where the line crosses the threshold
        N_star = (THRESHOLD_A / d) ** 2
        label = rf"$\chi={chi}$, $t={step}$" if step == STEPS[-1] else None
        ax.axhline(d, color=COLORS[chi], ls=LSTYLE[step], lw=1.4, alpha=0.85,
                   label=label)
        # mark crossing
        if 1e2 < N_star < 1e7:
            ax.plot(N_star, d, "o", color=COLORS[chi], ms=5, zorder=5)

# Step labels on right edge (inside axes)
for step in STEPS:
    d_ref = exact_ks[(14, step)]
    ax.text(8e6, d_ref * 1.08, f"$t={step}$", va="bottom", ha="right",
            fontsize=8, color="#888888")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Shot count $N$", fontsize=12)
ax.set_ylabel(r"$d_\mathrm{KS}$", fontsize=12)
ax.set_title(r"$\chi\to\chi'=17$ indistinguishability boundary, $5\times5\times15$ cubic lattice",
             fontsize=10)
ax.set_xlim(1e2, 1e7)
ax.set_ylim(5e-4, 3e-1)
ax.grid(True, which="both", lw=0.3, alpha=0.4)

# Custom legend: chi colours + step linestyles
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
handles = [
    Patch(facecolor="gray", alpha=0.20, edgecolor="none"),
    Line2D([0], [0], color="gray", lw=1.5),
]
labels = ["indistinguishable (5%)", r"$d_\mathrm{KS}^{5\%}(N)$"]
for chi in CHIS:
    handles.append(Line2D([0], [0], color=COLORS[chi], lw=2))
    labels.append(rf"$\chi={chi}$ vs $\chi=17$")
for step in STEPS:
    handles.append(Line2D([0], [0], color="k", ls=LSTYLE[step], lw=1.2))
    labels.append(rf"$t={step}$")

ax.legend(handles, labels, fontsize=8, loc="lower left", framealpha=0.9, ncol=2)

plt.tight_layout()
out = os.path.join(FIGS, "pvalue_boundary_3d.png")
plt.savefig(out, dpi=150)
print(f"Saved {out}")

# ── Print N* table ────────────────────────────────────────────────────────────
print(f"\n{'chi':>4}  {'step':>4}  {'d_KS':>8}  {'N* (shots)':>12}")
print("─" * 36)
for step in STEPS:
    for chi in CHIS:
        d = exact_ks[(chi, step)]
        N_star = (THRESHOLD_A / d) ** 2
        print(f"{chi:>4}  {step:>4}  {d:>8.4f}  {N_star:>12,.0f}")
    print()
