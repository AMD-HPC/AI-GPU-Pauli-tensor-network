#!/usr/bin/env python3
"""SUPERSEDED by scripts/plot_rail_walkforward.py (Figure 2 in papers/distances).

This script fits a single global line to the full kept-messages run (in-sample) and
scores the restart run against that other run's fit.  The walk-forward script predicts
each run from its own past only (online, no reference run needed), which is Paolo's
intent for the anomaly detection section.  This file is kept for reference only.

Original usage:
  /scratch/.venv/bin/python3 scripts/plot_arima_rail.py --out fig_arima.png
"""
import argparse
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

LOGDIR = "logs/repro_fixed/normbp"
LOGS = {
    "restart": f"{LOGDIR}/21x21_k1_chi20_c10_10_chi60.log",
    "kept":    f"{LOGDIR}/21x21_k1_chi20_c10_10_chi_keep.log",
}
VENV = "/scratch/.venv/bin/python3"


def parse_output(text):
    rows = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or not parts[0].isdigit():
            continue
        t = int(parts[0])
        rows[t] = float(parts[1])   # ks
    return rows


def load(key):
    result = subprocess.run(
        [sys.executable, "scripts/nvt_maps.py", LOGS[key], "--shape", "21,21"],
        capture_output=True, text=True
    )
    return parse_output(result.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fig_arima.png")
    ap.add_argument("--step_min", type=int, default=2)
    ap.add_argument("--step_max", type=int, default=60)
    ap.add_argument("--order", type=int, default=4, help="AR order")
    a = ap.parse_args()

    kept    = load("kept")
    restart = load("restart")

    steps = sorted(t for t in kept if a.step_min <= t <= a.step_max)
    y_kept    = np.array([kept[t]    for t in steps])
    y_restart = np.array([restart[t] for t in steps])

    log_kept    = np.log10(y_kept)
    log_restart = np.log10(y_restart)
    xs = np.array(steps, dtype=float)

    def linreg(x, y):
        coeffs = np.polyfit(x, y, 1)
        fit    = np.polyval(coeffs, x)
        resid  = y - fit
        sigma  = resid.std()
        return fit, sigma, coeffs

    fit_kept,    sigma_kept,    _ = linreg(xs, log_kept)
    fit_restart, sigma_restart, _ = linreg(xs, log_restart)

    anom_score = (log_restart - fit_kept) / sigma_kept

    # ── plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7),
                                    gridspec_kw={"height_ratios": [2, 1]},
                                    sharex=True)

    # top: actual vs AR(4) fit
    ax1.semilogy(steps, y_kept,    color="#2980b9", lw=1.5, ls="--", label="kept (actual)")
    ax1.semilogy(steps, y_restart, color="#c0392b", lw=1.5, ls="-",  label="restart (actual)")
    ax1.semilogy(steps, 10**fit_kept,    color="#27ae60", lw=1.5, ls="-",  label="linear fit (kept)")
    ax1.semilogy(steps, 10**fit_restart, color="#e67e22", lw=1.5, ls="-",  label="linear fit (restart)")
    ax1.fill_between(steps, 10**(fit_kept - sigma_kept), 10**(fit_kept + sigma_kept),
                     color="#27ae60", alpha=0.15, label=r"$\pm1\sigma$ (kept)")
    ax1.fill_between(steps, 10**(fit_restart - sigma_restart), 10**(fit_restart + sigma_restart),
                     color="#e67e22", alpha=0.15, label=r"$\pm1\sigma$ (restart)")
    ax1.axvline(24, color="#888", lw=0.8, ls=":")
    ax1.set_ylabel(r"$d_\mathrm{KS}$ (step $t \to t+1$)", fontsize=11)
    ax1.legend(fontsize=9, loc="upper right")
    ax1.grid(True, which="both", lw=0.3, alpha=0.5)

    # bottom: anomaly score of restart run
    ax2.bar(steps, anom_score, color=["#c0392b" if s > 3 else "#aaaaaa" for s in anom_score],
            width=0.8)
    ax2.axhline(1,  color="#e67e22", lw=1.0, ls="--", label=r"1$\sigma$")
    ax2.axhline(-1, color="#e67e22", lw=1.0, ls="--")
    ax2.axvline(24, color="#888", lw=0.8, ls=":")
    ax2.set_ylabel(r"anomaly score ($\sigma$)", fontsize=11)
    ax2.set_xlabel("step $t$", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, lw=0.3, alpha=0.5)
    ax2.set_xlim(a.step_min, a.step_max)

    fig.suptitle(
        r"Linear regression (log space) — restart vs kept, $21\times21$, $\chi=20$",
        fontsize=11
    )
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
