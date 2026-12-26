#!/usr/bin/env python3
"""Companion figure for Section 3.3: BP self-rail vs adequacy criterion.

Shows that the spike in d_KS(chi=50->60) at step 18 is caused by a
BP convergence transient in chi=60, identified by the step-to-step rail.

Three curves (steps 2-20):
  chi=60 self-rail  : d_KS(p(v,t), p(v,t+1)) within chi=60 -- spikes at steps 17->18, 18->19
  chi=50 self-rail  : d_KS(p(v,t), p(v,t+1)) within chi=50 -- smooth
  chi=50->60 cross  : d_KS(chi=50, chi=60) at each step     -- spikes at step 18

Usage (repo root):
  python3 scripts/plot_bp_rail_vs_adequacy.py --out papers/distances/fig_bp_rail.png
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

AQ = "logs/adequacy_sweep"


def self_rail(log_path, tmax=20):
    """Step-to-step d_KS within a single run."""
    steps, n = read_maps(log_path)
    p = pdf(n)
    result = {}
    for k in range(len(steps) - 1):
        t = int(steps[k])
        if t >= tmax:
            break
        d = distances(p[k], p[k + 1])
        result[t] = d["ks"]   # keyed by the earlier step (t -> t+1)
    return result


def cross_ks(lo_path, hi_path, tmax=20):
    """d_KS between two runs at each common step."""
    steps_lo, n_lo = read_maps(lo_path)
    steps_hi, n_hi = read_maps(hi_path)
    p_lo, p_hi = pdf(n_lo), pdf(n_hi)
    ia = {t: k for k, t in enumerate(steps_lo.tolist())}
    ib = {t: k for k, t in enumerate(steps_hi.tolist())}
    common = sorted(t for t in set(steps_lo.tolist()) & set(steps_hi.tolist()) if t <= tmax)
    return {t: distances(p_lo[ia[t]], p_hi[ib[t]])["ks"] for t in common}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="papers/distances/fig_bp_rail.png")
    ap.add_argument("--tmax", type=int, default=20)
    a = ap.parse_args()

    chi50_log = f"{AQ}/21x21_chi50_k3_40steps.log"
    chi60_log = f"{AQ}/21x21_chi60_k3_40steps.log"

    rail50 = self_rail(chi50_log, tmax=a.tmax)
    rail60 = self_rail(chi60_log, tmax=a.tmax)
    cross  = cross_ks(chi50_log, chi60_log, tmax=a.tmax)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    CMAP = plt.cm.tab10
    # self-rail steps are keyed by the earlier step t (represents t->t+1 transition)
    # plot at x = t + 0.5 for the midpoint, or just at t+1 (the step being "corrupted")
    # convention: plot rail[t] at x = t+1 (the step that arrives corrupted)
    xs50 = sorted(rail50); ys50 = [rail50[t] for t in xs50]
    xs60 = sorted(rail60); ys60 = [rail60[t] for t in xs60]
    xsc  = sorted(cross);  ysc  = [cross[t]  for t in xsc]

    ax.semilogy([t + 1 for t in xs50], ys50, color="#2196F3", lw=1.5, ls="--",
                label=r"$\chi=50$ self-rail $d_\mathrm{KS}(t{\to}t{+}1)$")
    ax.semilogy([t + 1 for t in xs60], ys60, color="#E91E63", lw=1.5, ls="--",
                label=r"$\chi=60$ self-rail $d_\mathrm{KS}(t{\to}t{+}1)$")
    ax.semilogy(xsc, ysc, color="#4CAF50", lw=2.0,
                label=r"$\chi{=}50{\to}60$ adequacy $d_\mathrm{KS}$")

    # mark step 18 with a vertical dashed line
    ax.axvline(18, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.text(18.2, 0.6, "step 18", fontsize=8, color="0.4", va="top")

    ax.set_xlabel("step $t$", fontsize=10)
    ax.set_ylabel(r"$d_\mathrm{KS}$", fontsize=10)
    ax.set_title(r"BP self-rail vs adequacy: $\chi=50\to60$", fontsize=10)
    ax.set_xlim(2, a.tmax)
    ax.set_ylim(1e-6, 1)
    ticks = [t for t in [2, 3, 5, 10, 20] if t <= a.tmax]
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(ticker.FixedLocator(range(2, a.tmax + 1)))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
