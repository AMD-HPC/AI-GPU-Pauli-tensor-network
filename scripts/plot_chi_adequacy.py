#!/usr/bin/env python3
"""Direction F: the adequacy criterion as a measurement.

For each consecutive pair (chi, next-chi), compute d_KS between the two n(v,t) maps at every
step.  For a shot budget N, the KS significance threshold is 1.36*sqrt(2/n_e), with the
effective sample size between two bounds (distances paper, Section 2):
  n_e = N*S(t)  every site an independent sample (optimistic: lowest threshold, earliest horizon)
  n_e = N       one site per shot                (pessimistic: flat threshold, latest horizon)
The horizon at chi is the first step where d_KS crosses the threshold: before it, chi and
next-chi produce maps that are indistinguishable at that budget; after it, the larger chi matters.
The horizon is reported as a range [optimistic, pessimistic].

Pairs used:
  11x11, chi x chi BP:  2->3, 3->4, 4->6, 6->8          (logs/cf_local/, logs/repro_fixed/normbp/)
  21x21, chi BP:        4->8 ... 50->60, seven pairs     (logs/adequacy_sweep/, logs/repro_fixed/normbp/)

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
    (30, 40, f"{NB}/21x21_k1_chi30_c10_10_chi_keep.log",         f"{AQ}/21x21_chi40_k3_40steps.log",                "21×21"),  # chi=30: k1 20-step; chi=40: k3 40-step
    (40, 50, f"{AQ}/21x21_chi40_k3_40steps.log",               f"{AQ}/21x21_chi50_k3_40steps.log",               "21×21"),  # both k3 40-step
    (50, 60, f"{AQ}/21x21_chi50_k3_40steps.log",               f"{AQ}/21x21_chi60_k3_40steps.log",               "21×21"),  # both k3 40-step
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


def horizon(steps, data, N, pessimistic=False):
    """first step where d_KS exceeds the KS threshold at budget N
    (n_e = N*S, or n_e = N if pessimistic)."""
    for t in steps:
        ne = N if pessimistic else N * data[t]["S"]
        thr = ks_threshold(ne, alpha=0.05, two_sample=True)
        if data[t]["ks"] > thr:
            return t
    return None


BAND_COLORS = {1e4: "0.55", 1e6: "0.80"}


def draw_bands(ax, opt):
    """one grey band per budget: from the lowest optimistic threshold (n_e = N*S, over the
    pairs) up to the pessimistic one (n_e = N, flat)."""
    for N in BUDGETS:
        ts = sorted(opt[N])
        lo = np.array([min(opt[N][t]) for t in ts])
        hi = np.full(len(ts), ks_threshold(N))
        ax.fill_between(ts, lo, hi, color=BAND_COLORS[N], alpha=0.45, lw=0, zorder=0,
                        label=BUDGET_LABELS[N] + r": $n_e$ from $NS$ to $N$")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="papers/distances/fig_chi_adequacy.png")
    ap.add_argument("--tmax11", type=int, default=20, help="last step shown, 11x11 panel")
    ap.add_argument("--tmin21", type=int, default=2, help="first step shown, 21x21 panel (at step 1 every pair is ~0)")
    ap.add_argument("--tmax21", type=int, default=20, help="last step shown, 21x21 panel (the sweep runs stop at 20)")
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # ── 11×11 panel ───────────────────────────────────────────────────────────
    ax = axes[0]
    print("11×11, chi x chi BP:")
    print(f"{'pair':>8}  {'horizon N=1e4 (n_e=N*S / n_e=N)':>32}  {'horizon N=1e6 (n_e=N*S / n_e=N)':>32}")
    opt = {}
    for i, (chi_lo, chi_hi, lo, hi, _) in enumerate(PAIRS_11):
        steps, data = load_pair(lo, hi)
        steps = [t for t in steps if t <= a.tmax11]
        xs = np.array(steps)
        ys = np.array([data[t]["ks"] for t in steps])
        color = CMAP(i)
        ax.semilogy(xs, ys, color=color, lw=1.5,
                    label=fr"$\chi={chi_lo}\to{chi_hi}$")
        for N in BUDGETS:
            for t in steps:
                opt.setdefault(N, {}).setdefault(t, []).append(ks_threshold(N * data[t]["S"]))
        h4 = horizon(steps, data, 1e4)
        h6 = horizon(steps, data, 1e6)
        p4 = horizon(steps, data, 1e4, pessimistic=True)
        p6 = horizon(steps, data, 1e6, pessimistic=True)
        fmt = lambda h: str(h) if h else '>' + str(a.tmax11)
        print(f"  {chi_lo:>2}->{chi_hi:<2}:  steps {fmt(h4):>3} / {fmt(p4):>3}                  "
              f"steps {fmt(h6):>3} / {fmt(p6):>3}")

    ax.set_title(r"11×11, $\chi\times\chi$ BP", fontsize=11)
    ax.set_xlabel("step $t$", fontsize=10)
    ax.set_ylabel(r"$d_\mathrm{KS}(\chi \to \chi')$", fontsize=10)
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.set_xlim(1, a.tmax11)
    tmax11_ticks = [t for t in [1, 2, 3, 5, 10, 20, 30, 40] if t <= a.tmax11 + 1]
    ax.set_xscale('log'); ax.xaxis.set_major_locator(ticker.FixedLocator(tmax11_ticks)); ax.xaxis.set_major_formatter(ticker.ScalarFormatter()); ax.xaxis.set_minor_locator(ticker.FixedLocator(range(1, a.tmax11 + 2))); ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    # threshold legend entries
    draw_bands(ax, opt)
    ax.set_ylim(1e-6, 1)
    ax.legend(fontsize=8, loc="lower right", ncol=2)

    # ── 21×21 panel ───────────────────────────────────────────────────────────
    ax = axes[1]
    print("\n21×21, chi BP:")
    print(f"{'pair':>8}  {'horizon N=1e4 (n_e=N*S / n_e=N)':>32}  {'horizon N=1e6 (n_e=N*S / n_e=N)':>32}")
    opt = {}
    for i, (chi_lo, chi_hi, lo, hi, _) in enumerate(PAIRS_21):
        steps, data = load_pair(lo, hi)
        steps = [t for t in steps if t <= a.tmax21]
        xs = np.array(steps)
        ys = np.array([data[t]["ks"] for t in steps])
        color = CMAP(i)
        ax.semilogy(xs, ys, color=color, lw=1.5,
                    label=fr"$\chi={chi_lo}\to{chi_hi}$")
        for N in BUDGETS:
            for t in steps:
                opt.setdefault(N, {}).setdefault(t, []).append(ks_threshold(N * data[t]["S"]))
        h4 = horizon(steps, data, 1e4)
        h6 = horizon(steps, data, 1e6)
        p4 = horizon(steps, data, 1e4, pessimistic=True)
        p6 = horizon(steps, data, 1e6, pessimistic=True)
        fmt = lambda h: str(h) if h else '>' + str(a.tmax21)
        print(f"  {chi_lo:>2}->{chi_hi:<2}:  steps {fmt(h4):>3} / {fmt(p4):>3}                  "
              f"steps {fmt(h6):>3} / {fmt(p6):>3}")

    ax.set_title(r"21×21, $\chi$ BP", fontsize=11)
    ax.set_xlabel("step $t$", fontsize=10)
    ax.set_ylabel(r"$d_\mathrm{KS}(\chi \to \chi')$", fontsize=10)
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.set_xlim(a.tmin21, a.tmax21)
    tmax21_ticks = [t for t in [1, 2, 3, 5, 10, 20, 30, 40] if t <= a.tmax21 + 1]
    ax.set_xscale('log'); ax.xaxis.set_major_locator(ticker.FixedLocator(tmax21_ticks)); ax.xaxis.set_major_formatter(ticker.ScalarFormatter()); ax.xaxis.set_minor_locator(ticker.FixedLocator(range(1, a.tmax21 + 2))); ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    draw_bands(ax, opt)
    ax.set_ylim(1e-6, 1)
    ax.legend(fontsize=8, loc="lower right", ncol=2)

    fig.suptitle(
        r"Adequacy horizon: $d_\mathrm{KS}(\chi \to \chi')$ vs significance threshold at $N$ shots",
        fontsize=11
    )
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
