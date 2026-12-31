#!/usr/bin/env python3
"""
plot_chi_adequacy_3d_ks.py — adequacy horizon for 5×5×15, three metrics.

Consecutive pairs (chi→chi+n, not all vs chi=17) test convergence directly:
if chi is sufficient, d(chi, chi') should be indistinguishable from shot noise.

Metrics:
  d_KSL    : level KS  — 1D KS on sorted site values (ignores spatial order).
  d_KS     : 3D CDF KS — max over 8 corner orientations of |F_A - F_B|.
  d_H      : Hellinger — bounded [0,1], sqrt-dampened, sensitive to frontier weight.

For each metric the significance threshold is calibrated via resampling on the
upper-chi reference of each pair (500 null pairs per step, N=10^4 and N=10^6).

Output:
  figs/chi_adequacy_3d_ks.png  — three panels (KSL, KS3D, Hellinger)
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
    17: "logs/zslab_5x5x15_k3_chi17_cut1e-10_gram64_c188.log",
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
    # site id = z*NX*NY + y*NX + x (x fastest), so the array is [z, y, x]
    a = shape_norm(a).reshape(NZ, NY, NX)
    b = shape_norm(b).reshape(NZ, NY, NX)
    best = 0.0
    for fx in (slice(None), slice(None, None, -1)):
        for fy in (slice(None), slice(None, None, -1)):
            for fz in (slice(None), slice(None, None, -1)):
                F_a = _cdf3d(a[fx, fy, fz])
                F_b = _cdf3d(b[fx, fy, fz])
                best = max(best, float(np.max(np.abs(F_a - F_b))))
    return best


def d_hellinger(a, b):
    """Hellinger distance: (1/sqrt(2)) * ||sqrt(p) - sqrt(q)||_2, bounded in [0,1]."""
    a, b = shape_norm(a), shape_norm(b)
    return float(np.sqrt(np.sum((np.sqrt(np.maximum(a, 0)) - np.sqrt(np.maximum(b, 0)))**2)) / np.sqrt(2))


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

# Consecutive pairs: (lower, upper) — each row is one curve
CHI_SORTED = sorted(RUNS.keys())
PAIRS  = [(CHI_SORTED[i], CHI_SORTED[i+1]) for i in range(len(CHI_SORTED)-1)]
COLORS = {(10,12): "#1a5494", (12,14): "#4499cc", (14,17): "#ee8833"}
LABELS = {(10,12): r"$\chi=10\to12$",
          (12,14): r"$\chi=12\to14$",
          (14,17): r"$\chi=14\to17$"}

# ── Compute distances ─────────────────────────────────────────────────────────

ksl  = {p: [] for p in PAIRS}
ks3d = {p: [] for p in PAIRS}
hell = {p: [] for p in PAIRS}
S_t  = []  # total un-normalised Pauli weight at chi_ref per step

for t in steps:
    S_t.append(nvt[CHI_REF][t].sum())
    for (lo, hi) in PAIRS:
        va = nvt[lo].get(t)
        vb = nvt[hi].get(t)
        if va is None or vb is None:
            ksl[(lo,hi)].append(np.nan)
            ks3d[(lo,hi)].append(np.nan)
            hell[(lo,hi)].append(np.nan)
        else:
            ksl[(lo,hi)].append(d_ksl(va, vb))
            ks3d[(lo,hi)].append(d_ks3d(va, vb))
            hell[(lo,hi)].append(d_hellinger(va, vb))

# ── Calibrate thresholds ──────────────────────────────────────────────────────
# Calibrate at every step; check stability.

S_t = np.array(S_t)

# Threshold: calibrated on the upper chi of each pair (conservative — if the
# upper distribution is the "truth", what is the null fluctuation?).
print("Calibrating thresholds via resampling (500 null pairs per step) ...")
thr_ksl_1e4  = {p: [] for p in PAIRS}
thr_ks3d_1e4 = {p: [] for p in PAIRS}
thr_hell_1e4 = {p: [] for p in PAIRS}
thr_ksl_1e6  = {p: [] for p in PAIRS}
thr_ks3d_1e6 = {p: [] for p in PAIRS}
thr_hell_1e6 = {p: [] for p in PAIRS}

for t in steps:
    for (lo, hi) in PAIRS:
        p_true = nvt[hi][t]   # upper chi is the reference for each pair
        thr_ksl_1e4[(lo,hi)].append(calibrate(p_true, d_ksl,      n_shots=10000,   n_trials=500))
        thr_ks3d_1e4[(lo,hi)].append(calibrate(p_true, d_ks3d,    n_shots=10000,   n_trials=500))
        thr_hell_1e4[(lo,hi)].append(calibrate(p_true, d_hellinger, n_shots=10000,  n_trials=500))
        thr_ksl_1e6[(lo,hi)].append(calibrate(p_true, d_ksl,      n_shots=1000000, n_trials=500))
        thr_ks3d_1e6[(lo,hi)].append(calibrate(p_true, d_ks3d,    n_shots=1000000, n_trials=500))
        thr_hell_1e6[(lo,hi)].append(calibrate(p_true, d_hellinger, n_shots=1000000, n_trials=500))
    print(f"  t={t:2d}  thr_KSL(14→17,1e4)={thr_ksl_1e4[(14,17)][-1]:.4f}  "
          f"thr_KS3D(14→17,1e4)={thr_ks3d_1e4[(14,17)][-1]:.4f}  "
          f"thr_H(14→17,1e4)={thr_hell_1e4[(14,17)][-1]:.4f}")

for p in PAIRS:
    thr_ksl_1e4[p]  = np.array(thr_ksl_1e4[p])
    thr_ks3d_1e4[p] = np.array(thr_ks3d_1e4[p])
    thr_hell_1e4[p] = np.array(thr_hell_1e4[p])
    thr_ksl_1e6[p]  = np.array(thr_ksl_1e6[p])
    thr_ks3d_1e6[p] = np.array(thr_ks3d_1e6[p])
    thr_hell_1e6[p] = np.array(thr_hell_1e6[p])

# ── Plot (three panels) ───────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

PANELS = [
    (axes[0], "KSL",  ksl,  thr_ksl_1e4,  thr_ksl_1e6,
     r"$d_\mathrm{KSL}$ (level KS)",
     r"Level KS ($d_\mathrm{KSL}$)"),
    (axes[1], "KS3D", ks3d, thr_ks3d_1e4, thr_ks3d_1e6,
     r"$d_\mathrm{KS}$ (3D CDF)",
     r"3D CDF KS ($d_\mathrm{KS}$, 8-corner)"),
    (axes[2], "H",    hell, thr_hell_1e4,  thr_hell_1e6,
     r"$d_H$ (Hellinger)",
     r"Hellinger ($d_H$, bounded $[0,1]$)"),
]

for ax, metric, dist, thr1e4, thr1e6, ylabel, title in PANELS:
    # Use the 14→17 pair threshold as the common band (most conservative)
    thr4 = thr1e4[(14, 17)]
    thr6 = thr1e6[(14, 17)]
    lower_1e4 = thr4 / np.sqrt(np.maximum(S_t, 1.0))
    lower_1e6 = thr6 / np.sqrt(np.maximum(S_t, 1.0))

    ax.fill_between(steps_arr, lower_1e4, thr4,
                    color="gray", alpha=0.35, linewidth=0, label=r"$N=10^4$ band")
    ax.fill_between(steps_arr, lower_1e6, thr6,
                    color="gray", alpha=0.18, linewidth=0, label=r"$N=10^6$ band")
    ax.plot(steps_arr, thr4, "-",  color="#777777", lw=0.8)
    ax.plot(steps_arr, thr6, "--", color="#aaaaaa", lw=0.8)

    for p in PAIRS:
        ax.plot(steps_arr, dist[p], "o-", color=COLORS[p], lw=1.8, ms=4,
                label=LABELS[p])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Trotter step $t$", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks([1, 2, 3, 5, 10, 15])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(steps_arr[0] * 0.8, steps_arr[-1] * 1.2)
    ax.set_ylim(5e-4, 5e-1)
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    ax.legend(fontsize=9, framealpha=0.9, loc="lower right")
    ax.set_title(title, fontsize=10)

fig.suptitle(r"Adequacy horizon, $5\times5\times15$ cubic lattice — consecutive pairs",
             fontsize=11)
plt.tight_layout()
out = os.path.join(FIGS, "chi_adequacy_3d_ks.png")
plt.savefig(out, dpi=150)
print(f"\nSaved {out}")

# ── Print comparison table ────────────────────────────────────────────────────

print(f"\n{'pair':>8}  {'t':>3}  {'d_KSL':>8}  {'d_KS3D':>8}  {'d_H':>8}  status[KSL/KS3D/H] at N=1e4")
print("─" * 90)
for i, t in enumerate(steps):
    for p in PAIRS:
        dl = ksl[p][i];  tl4 = thr_ksl_1e4[p][i];  tl6 = thr_ksl_1e6[p][i]
        dk = ks3d[p][i]; tk4 = thr_ks3d_1e4[p][i]; tk6 = thr_ks3d_1e6[p][i]
        dh = hell[p][i]; th4 = thr_hell_1e4[p][i];  th6 = thr_hell_1e6[p][i]
        sl4 = "A" if dl > tl4 else "b"
        sk4 = "A" if dk > tk4 else "b"
        sh4 = "A" if dh > th4 else "b"
        lbl = f"{p[0]}→{p[1]}"
        print(f"{lbl:>8}  {t:>3}  {dl:>8.4f}  {dk:>8.4f}  {dh:>8.4f}  "
              f"[{sl4}/{sk4}/{sh4}]  thr4=[{tl4:.4f}/{tk4:.4f}/{th4:.4f}]")
    print()
