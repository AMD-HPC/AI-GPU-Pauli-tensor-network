#!/usr/bin/env python3
"""
plot_chi_adequacy_3d.py — adequacy horizon for chi→chi'=17, 5×5×15 cubic lattice.

Reproduces the style of Figure 3 in the distances paper:
  - X-axis: Trotter step t (log scale)
  - Y-axis: d_KSL(chi→chi'=17, t) — level KS on sorted site values (log scale)
  - Colored solid lines: one per chi pair (chi=10, 12, 14)
  - Gray bands: 5% significance threshold at two shot budgets N
      upper edge (pessimistic, model=one): n_e = N         → thr = A/sqrt(N)
      lower edge (optimistic, independent): n_e = N·S(t)   → thr = A/sqrt(N·S(t))
    dark band: N=10^3,  light band: N=10^5

A line ABOVE the band → distributions distinguishable at budget N (chi inadequate).
A line BELOW the band → indistinguishable (chi adequate).
The adequacy horizon = step where the line first rises above the upper edge.

Threshold calibrated from resampling (model=one, 375 sites):
    A = 5.80e-02 × sqrt(1000) ≈ 1.834   (scales as 1/sqrt(n_e))

Usage:  python3 scripts/plot_chi_adequacy_3d.py
Output: figs/chi_adequacy_3d.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(REPO, "figs")
os.makedirs(FIGS, exist_ok=True)

RUNS = {
    10: "logs/zslab_5x5x15_k3_chi10_c188.log",
    12: "logs/zslab_5x5x15_k3_chi12_c188.log",
    14: "logs/zslab_5x5x15_k3_chi14_c188.log",
    17: "logs/zslab_5x5x15_k3_chi17_c188.log",
}
CHI_REF = 17
N_SITES = 375  # 5×5×15

# Threshold calibration: A = null-95% × sqrt(N_anchor), model=one
THRESHOLD_A = 5.80e-02 * np.sqrt(1000)   # ≈ 1.834

def threshold(n_e):
    return THRESHOLD_A / np.sqrt(n_e)


def parse_nvt(path, n_sites=N_SITES):
    data = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("PAULI_NLOC"):
                continue
            p = line.split()
            t = int(p[1])
            vals = np.array([float(x) for x in p[2:]])
            assert len(vals) == n_sites, f"Expected {n_sites}, got {len(vals)} in {path}"
            data[t] = vals
    return data


def ks_distance(a, b):
    """KS on the shape p(v,t) = n(v,t)/S(t), consistent with threshold calibration."""
    sa, sb = a.sum(), b.sum()
    if sa > 0: a = a / sa
    if sb > 0: b = b / sb
    combined = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), combined, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), combined, side="right") / len(b)
    return np.max(np.abs(cdf_a - cdf_b))


# ── Load logs ─────────────────────────────────────────────────────────────────
nvt = {chi: parse_nvt(os.path.join(REPO, path)) for chi, path in RUNS.items()}
steps = sorted(nvt[CHI_REF].keys())
steps_arr = np.array(steps)

COMPARE = [chi for chi in sorted(RUNS) if chi != CHI_REF]
COLORS  = {10: "#1a5494", 12: "#4499cc", 14: "#ee8833"}

# ── Compute d_KS and S(t) ────────────────────────────────────────────────────
ks = {chi: [] for chi in COMPARE}
S_t = []  # total Pauli weight at chi_ref

for t in steps:
    ref = nvt[CHI_REF][t]
    S_t.append(ref.sum())
    for chi in COMPARE:
        ks[chi].append(ks_distance(nvt[chi][t], ref) if t in nvt[chi] else np.nan)

S_t = np.array(S_t)

# ── Threshold bands ───────────────────────────────────────────────────────────
N_BUDGETS = [
    (1e3,  "gray",      0.30, r"$N=10^3$"),
    (1e5,  "gray",      0.14, r"$N=10^5$"),
]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))

for N_val, color, alpha, label in N_BUDGETS:
    thr_upper = np.full_like(steps_arr, threshold(N_val),    dtype=float)   # n_e = N (pessimistic)
    thr_lower = threshold(N_val * S_t)                                       # n_e = N·S(t) (optimistic)
    ax.fill_between(steps_arr, thr_lower, thr_upper,
                    color=color, alpha=alpha, linewidth=0)
    # label the upper edge at step 1
    ax.text(steps_arr[0] * 0.92, thr_upper[0], label,
            va="center", ha="right", fontsize=8, color="#666666")

for chi in COMPARE:
    ax.plot(steps_arr, ks[chi], "o-", color=COLORS[chi], lw=1.8, ms=4,
            label=rf"$\chi={chi}\to\chi'=17$")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Trotter step $t$", fontsize=12)
ax.set_ylabel(r"$d_\mathrm{KSL}(\chi\to\chi'=17)$", fontsize=12)
ax.set_title(r"Adequacy horizon, $5\times5\times15$ cubic lattice (3 MI100 GPUs)",
             fontsize=10)
ax.set_xlim(steps_arr[0] * 0.8, steps_arr[-1] * 1.2)
ax.set_xticks([1, 2, 3, 5, 10, 15])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_ylim(5e-4, 5e-1)
ax.legend(fontsize=10, framealpha=0.9, loc="lower right")
ax.grid(True, which="both", lw=0.3, alpha=0.4)

plt.tight_layout()
out = os.path.join(FIGS, "chi_adequacy_3d.png")
plt.savefig(out, dpi=150)
print(f"Saved {out}")

# ── Print horizon table ───────────────────────────────────────────────────────
print(f"\n{'chi':>4}  {'t':>3}  {'d_KS':>8}  {'thr(1e3)':>10}  {'thr(1e5)':>10}  status")
print("─" * 56)
for i, t in enumerate(steps):
    tu3 = threshold(1e3)
    tu5 = threshold(1e5)
    for chi in COMPARE:
        d = ks[chi][i]
        mark3 = "ABOVE" if d > tu3 else "below"
        mark5 = "ABOVE" if d > tu5 else "below"
        print(f"{chi:>4}  {t:>3}  {d:>8.4f}  {tu3:>10.4f}  {tu5:>10.4f}  "
              f"N=1e3:{mark3}  N=1e5:{mark5}")
    print()
