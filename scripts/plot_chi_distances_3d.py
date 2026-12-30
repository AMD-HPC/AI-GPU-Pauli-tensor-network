#!/usr/bin/env python3
"""
plot_chi_distances_3d.py — chi→chi' convergence via KS and TV distances
on the full 3D n(v,t) Pauli-weight map (5×5×15 cubic lattice).

For each Trotter step t, compare n_{chi}(v,t) vs n_{chi_ref}(v,t) where
chi_ref=17. Distances are computed on the shape p(v,t) = n(v,t)/S(t),
treating all 375 sites as the domain.

  d_KS(chi, t) = max_x |CDF_chi(x) - CDF_ref(x)|   (1D KS on sorted n values)
  d_TV(chi, t) = (1/2) sum_v |p_chi(v,t) - p_ref(v,t)|

Usage:  python3 scripts/plot_chi_distances_3d.py
Output: figs/chi_distances_3d.png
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


def parse_nvt(path, n_sites=N_SITES):
    """Return {step: np.array of n(v,t) for all sites}."""
    data = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("PAULI_NLOC"):
                continue
            p = line.split()
            t = int(p[1])
            vals = np.array([float(x) for x in p[2:]])
            assert len(vals) == n_sites, f"Expected {n_sites} sites, got {len(vals)}"
            data[t] = vals
    return data


def ks_distance(a, b):
    """1D KS distance between two discrete distributions over the same domain."""
    # treat n values as samples: sort both and compare empirical CDFs
    combined = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), combined, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), combined, side="right") / len(b)
    return np.max(np.abs(cdf_a - cdf_b))


def tv_distance(a, b):
    """Total variation on the shape (normalised distribution)."""
    sa, sb = a.sum(), b.sum()
    if sa < 1e-15 or sb < 1e-15:
        return 0.0
    pa, pb = a / sa, b / sb
    return 0.5 * np.sum(np.abs(pa - pb))


# ── Load all logs ─────────────────────────────────────────────────────────────
nvt = {chi: parse_nvt(os.path.join(REPO, path)) for chi, path in RUNS.items()}
steps = sorted(nvt[CHI_REF].keys())

COMPARE = [chi for chi in sorted(RUNS) if chi != CHI_REF]
COLORS  = {10: "#4477aa", 12: "#66aadd", 14: "#ee8833"}

# ── Compute distances ─────────────────────────────────────────────────────────
ks = {chi: [] for chi in COMPARE}
tv = {chi: [] for chi in COMPARE}

for t in steps:
    ref = nvt[CHI_REF][t]
    for chi in COMPARE:
        if t in nvt[chi]:
            ks[chi].append(ks_distance(nvt[chi][t], ref))
            tv[chi].append(tv_distance(nvt[chi][t], ref))
        else:
            ks[chi].append(np.nan)
            tv[chi].append(np.nan)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for chi in COMPARE:
    label = rf"$\chi={chi}$ vs $\chi=17$"
    axes[0].plot(steps, ks[chi], "o-", color=COLORS[chi], lw=1.6, ms=4, label=label)
    axes[1].plot(steps, tv[chi], "o-", color=COLORS[chi], lw=1.6, ms=4, label=label)

axes[0].set_title("KS distance", fontsize=11)
axes[1].set_title("Total variation", fontsize=11)

for ax in axes:
    ax.set_xlabel("Trotter step $t$", fontsize=11)
    ax.set_xlim(1, max(steps))
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(True, lw=0.4, alpha=0.5)

axes[0].set_ylabel(r"$d_\mathrm{KS}$", fontsize=11)
axes[1].set_ylabel(r"$d_\mathrm{TV}$", fontsize=11)

fig.suptitle(r"$\chi\to\chi'$ convergence, $5\times5\times15$ cubic lattice", fontsize=11)
plt.tight_layout()
out = os.path.join(FIGS, "chi_distances_3d.png")
plt.savefig(out, dpi=150)
print(f"Saved {out}")

# ── Print distance table ──────────────────────────────────────────────────────
print(f"\n{'t':>3}  ", end="")
for chi in COMPARE:
    print(f"KS(chi={chi})  TV(chi={chi})  ", end="")
print()
print("─" * (4 + len(COMPARE) * 26))
for i, t in enumerate(steps):
    print(f"{t:>3}  ", end="")
    for chi in COMPARE:
        print(f"  {ks[chi][i]:.4f}        {tv[chi][i]:.4f}    ", end="")
    print()
