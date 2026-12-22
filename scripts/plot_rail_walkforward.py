#!/usr/bin/env python3
"""The smoothness rail as an online anomaly detector (CF, 21 Dec 2026, for papers/distances §3.1).

For each run separately, the step-to-step distance d_KS(t -> t+1) is predicted one step ahead
from the run's own past only (Paolo's procedure): a straight line in log10 is fitted to the
points seen so far, the next point is predicted, its residual in units of the past residual
spread sigma is the score, and the point is then added to the training set and the line is
refitted. A point whose score exceeds the threshold is flagged and, with --exclude-flagged, kept
out of later fits, so the detector is not contaminated by the anomaly it found.

No second run is needed: the kept-messages run is shown only to check that the detector does not
fire on a run without a change of solution.

Usage (repo root):
  python3 scripts/plot_rail_walkforward.py --out papers/distances/fig_rail_walkforward.png
      [--start 12] [--min-train 5] [--threshold 5] [--exclude-flagged] [--window 0]
--window 0 is an expanding window; --window W keeps the last W training points.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvt_maps import read_maps, pdf, distances  # noqa: E402

LOGDIR = "logs/repro_fixed/normbp"
RUNS = {"restart": f"{LOGDIR}/21x21_k1_chi20_c10_10_chi60.log",
        "kept": f"{LOGDIR}/21x21_k1_chi20_c10_10_chi_keep.log"}


def ks_series(path):
    st, n = read_maps(path)
    p = pdf(n)
    return st[:-1].astype(int), np.array([distances(p[k], p[k + 1])["ks"] for k in range(len(st) - 1)])


def walk_forward(t, y, start, min_train, threshold, exclude, window):
    """one-step-ahead prediction of y (log10 d_KS); returns predictions, sigma, scores, flags"""
    i0 = int(np.searchsorted(t, start))
    train = []                                   # indices used for fitting
    pred = np.full(len(y), np.nan); sig = np.full(len(y), np.nan); z = np.full(len(y), np.nan)
    flag = np.zeros(len(y), bool)
    for k in range(i0, len(y)):
        tr = train[-window:] if window else train
        if len(tr) >= min_train:
            x = t[tr].astype(float); yy = y[tr]
            a, b = np.polyfit(x, yy, 1)
            s = (yy - (a * x + b)).std(ddof=2)
            pred[k] = a * t[k] + b; sig[k] = s; z[k] = (y[k] - pred[k]) / s
            flag[k] = z[k] > threshold                 # one-sided: only an increase is an anomaly
        if not (exclude and flag[k]):
            train.append(k)
    return pred, sig, z, flag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="fig_rail_walkforward.png")
    ap.add_argument("--start", type=int, default=12, help="first step used (the wave spreads before)")
    ap.add_argument("--min-train", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=5.0)
    ap.add_argument("--exclude-flagged", action="store_true")
    ap.add_argument("--window", type=int, default=0)
    a = ap.parse_args()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    style = {"restart": dict(color="#c0392b", ls="-"), "kept": dict(color="#2980b9", ls="--")}
    for name, path in RUNS.items():
        t, d = ks_series(path)
        y = np.log10(d)
        pred, sig, z, flag = walk_forward(t, y, a.start, a.min_train, a.threshold, a.exclude_flagged, a.window)
        ok = ~np.isnan(pred)
        ax1.semilogy(t, d, lw=1.5, label=f"{name}: $d_{{KS}}$", **style[name])
        ax1.semilogy(t[ok], 10 ** pred[ok], lw=0.8, marker=".", ms=3, alpha=0.7,
                     color=style[name]["color"], ls=":", label=f"{name}: one-step prediction")
        ax1.fill_between(t[ok], 10 ** (pred[ok] - a.threshold * sig[ok]), 10 ** (pred[ok] + a.threshold * sig[ok]),
                         color=style[name]["color"], alpha=0.10,
                         label=f"{name}: prediction $\\pm{a.threshold:g}\\sigma$")
        off = 0.2 if name == "restart" else -0.2
        ax2.bar(t[ok] + off, np.clip(z[ok], -6, 18), width=0.4, color=style[name]["color"], alpha=0.8, label=name)
        hits = [(int(t[k]), round(float(z[k]), 1)) for k in np.where(flag)[0]]
        top = int(np.nanargmax(z))
        print(f"{name:8s} largest score {z[top]:+.1f} at {t[top]}->{t[top] + 1}; flagged (> {a.threshold:g}): "
              + (", ".join(f"{s}->{s + 1} ({v:+.1f})" for s, v in hits) or "none"))
    ax1.set_ylabel(r"$d_\mathrm{KS}$ (step $t \to t+1$)")
    ax1.legend(fontsize=8, loc="upper right", ncol=2)
    ax1.grid(True, which="both", lw=0.3, alpha=0.5)
    ax2.axhline(a.threshold, color="#555", lw=1.0, ls="--", label=f"threshold {a.threshold:g}$\\sigma$")
    ax2.set_ylabel(r"score ($\sigma$ of the past fit)")
    ax2.set_xlabel("step $t$ (the pair $t \\to t+1$)")
    ax2.set_ylim(-6, 18)   # bars clipped to this range (a drop is not an anomaly: one-sided test)
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, lw=0.3, alpha=0.5)
    window = "expanding window" if not a.window else f"window {a.window}"
    fig.suptitle(f"One-step-ahead linear prediction (log scale) from each run's own past, {window}, "
                 f"from step {a.start}; $21\\times21$, $\\chi=20$", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
