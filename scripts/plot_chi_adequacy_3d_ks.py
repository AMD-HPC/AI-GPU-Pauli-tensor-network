#!/usr/bin/env python3
"""
plot_chi_adequacy_3d_ks.py — adequacy horizon comparing d_KSL and d_KS for 5×5×15.

d_KSL : level KS — 1D KS on sorted site values (ignores spatial order).
d_KS  : 3D CDF KS — max over all 8 corner orientations of the 3D cumsum CDF
         difference, i.e. max_{corner, (x,y,z)} |F_A(x,y,z) - F_B(x,y,z)|.

For each metric the significance threshold is calibrated independently via
resampling on the chi=17 reference map (500 null pairs per step, N=1000 shots).

Output:
  figs/chi_adequacy_3d_ks.png  — both metrics side by side (two panels)
  Console: tables of distances and calibrated thresholds per step.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS   = os.path.join(REPO, "figs")
os.makedirs(FIGS, exist_ok=True)

RUNS = {
    10: "logs/zslab_5x5x15_k3_chi10_c188.log",
    12: "logs/zslab_5x5x15_k3_chi12_c188.log",
    14: "logs/zslab_5x5x15_k3_chi14_c188.log",
    17: "logs/zslab_5x5x15_k3_chi17_c188.log",
}
CHI_REF = 17
NX, NY, NZ = 5, 5, 15   # 5×5×15 cubic lattice
N_SITES = NX * NY * NZ  # 375

rng = np.random.default_rng(42)

# ── Parsers ───────────────────────────────────────────────────────────────────

def parse_nvt(path):
    data = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("PAULI_NLOC"):
                continue
            p = line.split()
            t = int(p[1])
            vals = np.array([float(x) for x in p[2:]])
            assert len(vals) == N_SITES, f"{path}: expected {N_SITES} got {len(vals)}"
            data[t] = vals
    return data


def shape_norm(v):
    s = v.sum()
    return v / s if s > 0 else v


# ── Distance functions ────────────────────────────────────────────────────────

def d_ksl(a, b):
    """Level KS: 1D KS on sorted values (ignores spatial structure)."""
    a, b = shape_norm(a), shape_norm(b)
    combined = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), combined, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), combined, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _cdf3d(p):
    """Cumulative sum F[x,y,z] = sum_{x'<=x, y'<=y, z'<=z} p[x',y',z']."""
    return np.cumsum(np.cumsum(np.cumsum(p, axis=0), axis=1), axis=2)


def d_ks3d(a, b):
    """3D CDF KS: max over 8 corner orientations of |F_A - F_B|."""
    a = shape_norm(a).reshape(NX, NY, NZ)
    b = shape_norm(b).reshape(NX, NY, NZ)
    best = 0.0
    for fx in (slice(None), slice(None, None, -1)):
        for fy in (slice(None), slice(None, None, -1)):
            for fz in (slice(None), slice(None, None, -1)):
                F_a = _cdf3d(a[fx, fy, fz])
                F_b = _cdf3d(b[fx, fy, fz])
                best = max(best, float(np.max(np.abs(F_a - F_b))))
    return best


# ── Resampling calibration ────────────────────────────────────────────────────

def calibrate(p_true, fn, n_shots=1000, n_trials=500, alpha=0.05):
    """
    Null distribution of fn(p_hat_1, p_hat_2) where both are drawn from p_true.
    Returns the (1-alpha) quantile.
    """
    p = shape_norm(p_true)
    vals = []
    for _ in range(n_trials):
        counts1 = rng.multinomial(n_shots, p) / n_shots
        counts2 = rng.multinomial(n_shots, p) / n_shots
        vals.append(fn(counts1, counts2))
    return float(np.quantile(vals, 1 - alpha))


# ── Load data ─────────────────────────────────────────────────────────────────

nvt   = {chi: parse_nvt(os.path.join(REPO, path)) for chi, path in RUNS.items()}
steps = sorted(nvt[CHI_REF].keys())
steps_arr = np.array(steps)
COMPARE = [chi for chi in sorted(RUNS) if chi != CHI_REF]
COLORS  = {10: "#1a5494", 12: "#4499cc", 14: "#ee8833"}

# ── Compute distances ─────────────────────────────────────────────────────────

ksl  = {chi: [] for chi in COMPARE}
ks3d = {chi: [] for chi in COMPARE}
S_t  = []  # total un-normalised Pauli weight at chi_ref per step

for t in steps:
    ref = nvt[CHI_REF][t]
    S_t.append(ref.sum())
    for chi in COMPARE:
        v = nvt[chi].get(t)
        if v is None:
            ksl[chi].append(np.nan); ks3d[chi].append(np.nan)
        else:
            ksl[chi].append(d_ksl(v, ref))
            ks3d[chi].append(d_ks3d(v, ref))

# ── Calibrate thresholds ──────────────────────────────────────────────────────
# Calibrate at every step; check stability.

S_t = np.array(S_t)

print("Calibrating thresholds via resampling (500 null pairs per step) ...")
thr_ksl_1e4  = []
thr_ks3d_1e4 = []
thr_ksl_1e6  = []
thr_ks3d_1e6 = []

for t in steps:
    p_true = nvt[CHI_REF][t]
    thr_ksl_1e4.append(calibrate(p_true, d_ksl,  n_shots=10000,  n_trials=500))
    thr_ks3d_1e4.append(calibrate(p_true, d_ks3d, n_shots=10000,  n_trials=500))
    thr_ksl_1e6.append(calibrate(p_true, d_ksl,  n_shots=1000000, n_trials=500))
    thr_ks3d_1e6.append(calibrate(p_true, d_ks3d, n_shots=1000000, n_trials=500))
    print(f"  t={t:2d}  thr_KSL(1e4)={thr_ksl_1e4[-1]:.4f}  "
          f"thr_KS3D(1e4)={thr_ks3d_1e4[-1]:.4f}  thr_KS3D(1e6)={thr_ks3d_1e6[-1]:.4f}")

thr_ksl_1e4  = np.array(thr_ksl_1e4)
thr_ks3d_1e4 = np.array(thr_ks3d_1e4)
thr_ksl_1e6  = np.array(thr_ksl_1e6)
thr_ks3d_1e6 = np.array(thr_ks3d_1e6)

# ── Plot (two panels) ─────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, metric, dist, thr1e4, thr1e6, label in [
    (axes[0], "KSL",  ksl,  thr_ksl_1e4,  thr_ksl_1e6,
     r"$d_\mathrm{KSL}$ (level KS)"),
    (axes[1], "KS3D", ks3d, thr_ks3d_1e4, thr_ks3d_1e6,
     r"$d_\mathrm{KS}$ (3D CDF)"),
]:
    # Each N gives a band: upper edge (pessimistic, n_e=N) to lower edge
    # (optimistic, n_e=N·S(t)).  Threshold scales as 1/sqrt(n_e), so the
    # lower edge = thr(N) / sqrt(S(t)).
    lower_1e4 = thr1e4 / np.sqrt(np.maximum(S_t, 1.0))
    lower_1e6 = thr1e6 / np.sqrt(np.maximum(S_t, 1.0))

    ax.fill_between(steps_arr, lower_1e4, thr1e4,
                    color="gray", alpha=0.35, linewidth=0, label=r"$N=10^4$ band")
    ax.fill_between(steps_arr, lower_1e6, thr1e6,
                    color="gray", alpha=0.18, linewidth=0, label=r"$N=10^6$ band")
    ax.plot(steps_arr, thr1e4, "-",  color="#777777", lw=0.8)
    ax.plot(steps_arr, thr1e6, "--", color="#aaaaaa", lw=0.8)

    for chi in COMPARE:
        ax.plot(steps_arr, dist[chi], "o-", color=COLORS[chi], lw=1.8, ms=4,
                label=rf"$\chi={chi}\to17$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Trotter step $t$", fontsize=12)
    ax.set_ylabel(label, fontsize=12)
    ax.set_xticks([1, 2, 3, 5, 10, 15])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(steps_arr[0] * 0.8, steps_arr[-1] * 1.2)
    ax.set_ylim(5e-4, 5e-1)
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    ax.legend(fontsize=9, framealpha=0.9, loc="lower right")

axes[0].set_title(r"Level KS ($d_\mathrm{KSL}$)", fontsize=11)
axes[1].set_title(r"3D CDF KS ($d_\mathrm{KS}$, 8-corner max)", fontsize=11)

fig.suptitle(r"Adequacy horizon, $5\times5\times15$ cubic lattice, $\chi'=17$",
             fontsize=11)
plt.tight_layout()
out = os.path.join(FIGS, "chi_adequacy_3d_ks.png")
plt.savefig(out, dpi=150)
print(f"\nSaved {out}")

# ── Print comparison table ────────────────────────────────────────────────────

print(f"\n{'chi':>4}  {'t':>3}  {'d_KSL':>8}  {'tKSL_4':>8}  {'tKSL_6':>8}  "
      f"{'d_KS3D':>8}  {'tKS3D_4':>8}  {'tKS3D_6':>8}  status[1e4/1e6]")
print("─" * 90)
for i, t in enumerate(steps):
    for chi in COMPARE:
        dl = ksl[chi][i];  tl = thr_ksl_1e4[i];  tl6 = thr_ksl_1e6[i]
        dk = ks3d[chi][i]; tk = thr_ks3d_1e4[i]; tk6 = thr_ks3d_1e6[i]
        sl4 = "ABOVE" if dl > tl  else "below"
        sl6 = "ABOVE" if dl > tl6 else "below"
        sk4 = "ABOVE" if dk > tk  else "below"
        sk6 = "ABOVE" if dk > tk6 else "below"
        print(f"{chi:>4}  {t:>3}  {dl:>8.4f}  {tl:>8.4f}  {tl6:>8.4f}  "
              f"{dk:>8.4f}  {tk:>8.4f}  {tk6:>8.4f}  "
              f"KSL:[{sl4}/{sl6}]  KS3D:[{sk4}/{sk6}]")
    print()
