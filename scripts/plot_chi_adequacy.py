#!/usr/bin/env python3
"""Direction F: the adequacy criterion as a measurement.

For each consecutive pair (chi, next-chi), compute d_KS between the two n(v,t) maps at every
step.  For a shot budget N, the KS significance threshold is 1.36*sqrt(2/n_e), n_e = N*S(t).
The horizon at chi is the first step where d_KS crosses that threshold: before it, chi and
next-chi produce maps that are indistinguishable at that budget; after it, the larger chi matters.

Pairs used:
  11x11, chi x chi BP:  2->3, 3->4, 4->6, 6->8   (logs/cf_local/ and logs/repro_fixed/normbp/)
  21x21, chi BP:        20->30                      (logs/repro_fixed/normbp/)

Usage (repo root):
  python3 scripts/plot_chi_adequacy.py --out papers/distances/fig_chi_adequacy.png
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvt_maps import read_maps, pdf, size, distances, ks_threshold  # noqa: E402

# ── data sources ──────────────────────────────────────────────────────────────
CL = "logs/cf_local"
NB = "logs/repro_fixed/normbp"
AQ = "logs/adequacy_sweep"

PAIRS_11 = [
    (2, 3,  f"{CL}/11x11_chi2_full.log",          f"{CL}/11x11_chi3_full.log",           "11×11"),
    (3, 4,  f"{CL}/11x11_chi3_full.log",           f"{CL}/11x11_chi4_full.log",           "11×11"),
    (4, 6,  f"{CL}/11x11_chi4_full.log",           f"{NB}/11x11_k1_chi6_c5_5_full.log",   "11×11"),
    (6, 8,  f"{NB}/11x11_k1_chi6_c5_5_full.log",  f"{NB}/11x11_k1_chi8_c5_5_full.log",   "11×11"),
]
PAIRS_21 = [
    (4,  8,  f"{AQ}/21x21_chi4_chi_keep.log",                    f"{AQ}/21x21_chi8_chi_keep.log",                   "21×21"),
    (8,  12, f"{AQ}/21x21_chi8_chi_keep.log",                    f"{AQ}/21x21_chi12_chi_keep.log",                  "21×21"),
    (12, 20, f"{AQ}/21x21_chi12_chi_keep.log",                   f"{NB}/21x21_k1_chi20_c10_10_chi_keep.log",        "21×21"),
    (20, 30, f"{NB}/21x21_k1_chi20_c10_10_chi_keep.log",         f"{NB}/21x21_k1_chi30_c10_10_chi_keep.log",        "21×21"),
    (30, 40, f"{NB}/21x21_k1_chi30_c10_10_chi_keep.log",         f"{AQ}/21x21_chi40_k3_chi_keep.log",               "21×21"),  # chi=30: k1 (repro_fixed); chi=40: k3
    (40, 50, f"{AQ}/21x21_chi40_k3_chi_keep.log",               f"{AQ}/21x21_chi50_k3_chi_keep.log",               "21×21"),  # both k3
    (50, 60, f"{AQ}/21x21_chi50_k3_chi_keep.log",               f"{AQ}/21x21_chi60_k3_chi_keep.log",               "21×21"),  # both k3
]

BUDGETS = [1e4, 1e6]
BUDGET_STYLES = {1e4: dict(ls="--", lw=0.9, alpha=0.7), 1e6: dict(ls=":", lw=0.9, alpha=0.7)}
BUDGET_LABELS = {1e4: r"$10^4$ shots", 1e6: r"$10^6$ shots"}
CMAP = plt.cm.tab10


def load_pair(lo, hi):
    sa, na = read_maps(lo)
    sb, nb = read_maps(hi)
    common = sorted(set(sa.tolist()) & set(sb.tolist()))
    ia = {t: k for k, t in enumerate(sa.tolist())}
    ib = {t: k for k, t in enumerate(sb.tolist())}
    pa, pb = pdf(na), pdf(nb)
    Sa, Sb = size(na), size(nb)
    result = {}
    for t in common:
        d = distances(pa[ia[t]], pb[ib[t]])
        S_mean = 0.5 * (Sa[ia[t]] + Sb[ib[t]])
        result[t] = {"ks": d["ks"], "S": S_mean}
    return sorted(result), result


def horizon(steps, data, N):
    """first step where d_KS exceeds the KS threshold at budget N (using n_e = N*S)."""
    for t in steps:
        thr = ks_threshold(N * data[t]["S"], alpha=0.05, two_sample=True)
        if data[t]["ks"] > thr:
            return t
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="papers/distances/fig_chi_adequacy.png")
    ap.add_argument("--tmax11", type=int, default=20, help="last step shown, 11x11 panel")
    ap.add_argument("--tmax21", type=int, default=20, help="last step shown, 21x21 panel (the sweep runs stop at 20)")
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # ── 11×11 panel ───────────────────────────────────────────────────────────
    ax = axes[0]
    print("11×11, chi x chi BP:")
    print(f"{'pair':>8}  {'horizon N=1e4':>14}  {'horizon N=1e6':>14}")
    for i, (chi_lo, chi_hi, lo, hi, _) in enumerate(PAIRS_11):
        steps, data = load_pair(lo, hi)
        steps = [t for t in steps if t <= a.tmax11]
        xs = np.array(steps)
        ys = np.array([data[t]["ks"] for t in steps])
        color = CMAP(i)
        ax.semilogy(xs, ys, color=color, lw=1.5,
                    label=fr"$\chi={chi_lo}\to{chi_hi}$")
        for N in BUDGETS:
            thr = np.array([ks_threshold(N * data[t]["S"]) for t in steps])
            ax.semilogy(xs, thr, color=color, **BUDGET_STYLES[N])
            h = horizon(steps, data, N)
            if h is not None:
                ax.axvline(h, color=color, lw=0.5, alpha=0.4)
        h4 = horizon(steps, data, 1e4)
        h6 = horizon(steps, data, 1e6)
        print(f"  {chi_lo}->{chi_hi:>2}:  step {str(h4) if h4 else '>'+str(a.tmax11):>5}             "
              f"step {str(h6) if h6 else '>'+str(a.tmax11):>5}")

    ax.set_title(r"11×11, $\chi\times\chi$ BP", fontsize=11)
    ax.set_xlabel("step $t$", fontsize=10)
    ax.set_ylabel(r"$d_\mathrm{KS}(\chi \to \chi')$", fontsize=10)
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.set_xlim(1, a.tmax11)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5)); ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    # threshold legend entries
    for N in BUDGETS:
        ax.plot([], [], color="gray", label=BUDGET_LABELS[N], **BUDGET_STYLES[N])
    ax.legend(fontsize=8, loc="lower right")

    # ── 21×21 panel ───────────────────────────────────────────────────────────
    ax = axes[1]
    print("\n21×21, chi BP:")
    print(f"{'pair':>8}  {'horizon N=1e4':>14}  {'horizon N=1e6':>14}")
    for i, (chi_lo, chi_hi, lo, hi, _) in enumerate(PAIRS_21):
        steps, data = load_pair(lo, hi)
        steps = [t for t in steps if t <= a.tmax21]
        xs = np.array(steps)
        ys = np.array([data[t]["ks"] for t in steps])
        color = CMAP(i)
        ax.semilogy(xs, ys, color=color, lw=1.5,
                    label=fr"$\chi={chi_lo}\to{chi_hi}$")
        for N in BUDGETS:
            thr = np.array([ks_threshold(N * data[t]["S"]) for t in steps])
            ax.semilogy(xs, thr, color=color, **BUDGET_STYLES[N])
            h = horizon(steps, data, N)
            if h is not None:
                ax.axvline(h, color=color, lw=0.5, alpha=0.4)
        h4 = horizon(steps, data, 1e4)
        h6 = horizon(steps, data, 1e6)
        print(f"  {chi_lo}->{chi_hi}:  step {str(h4) if h4 else '>'+str(a.tmax21):>5}             "
              f"step {str(h6) if h6 else '>'+str(a.tmax21):>5}")

    ax.set_title(r"21×21, $\chi$ BP", fontsize=11)
    ax.set_xlabel("step $t$", fontsize=10)
    ax.set_ylabel(r"$d_\mathrm{KS}(\chi \to \chi')$", fontsize=10)
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.set_xlim(1, a.tmax21)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5)); ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    for N in BUDGETS:
        ax.plot([], [], color="gray", label=BUDGET_LABELS[N], **BUDGET_STYLES[N])
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        r"Adequacy horizon: $d_\mathrm{KS}(\chi \to \chi')$ vs significance threshold at $N$ shots",
        fontsize=11
    )
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
