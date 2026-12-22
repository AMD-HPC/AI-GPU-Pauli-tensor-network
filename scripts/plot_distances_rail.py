#!/usr/bin/env python3
"""Plot step-to-step distances for the restart run vs kept-messages run.

Usage:
  python3 scripts/plot_distances_rail.py --out fig_rail.png
"""
import argparse
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

LOGDIR = "logs/repro_fixed/normbp"
LOGS = {
    "restart": f"{LOGDIR}/21x21_k1_chi20_c10_10_chi60.log",
    "kept":    f"{LOGDIR}/21x21_k1_chi20_c10_10_chi_keep.log",
}
MEASURES = ["ks", "ksL", "tv", "hel"]
LABELS   = [r"$d_\mathrm{KS}$", r"$d_\mathrm{KSL}$", r"$d_\mathrm{tv}$", r"$d_\mathrm{H}$"]
COLORS   = {"restart": "#c0392b", "kept": "#2980b9"}
STYLES   = {"restart": "-",       "kept":  "--"}


def parse_output(text):
    steps, rows = [], {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or not parts[0].isdigit():
            continue
        t = int(parts[0])
        steps.append(t)
        rows[t] = {
            "ks":  float(parts[1]),
            "ksL": float(parts[2]),
            "cvm": float(parts[3]),
            "tv":  float(parts[4]),
            "hel": float(parts[5]),
            "js":  float(parts[6]),
        }
    return steps, rows


def load(key):
    result = subprocess.run(
        [sys.executable, "scripts/nvt_maps.py", LOGS[key], "--shape", "21,21"],
        capture_output=True, text=True
    )
    return parse_output(result.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fig_rail.png")
    ap.add_argument("--step_min", type=int, default=2)
    ap.add_argument("--step_max", type=int, default=60)
    a = ap.parse_args()

    data = {k: load(k) for k in LOGS}

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.flatten()

    for ax, m, lbl in zip(axes, MEASURES, LABELS):
        for key in ("restart", "kept"):
            steps, rows = data[key]
            xs = [t for t in steps if a.step_min <= t <= a.step_max]
            ys = [rows[t][m] for t in xs]
            ax.semilogy(xs, ys,
                        color=COLORS[key], ls=STYLES[key], lw=1.5,
                        label=key)
        ax.axvline(24, color="#888888", lw=0.8, ls=":")
        ax.set_ylabel(lbl, fontsize=11)
        ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        ax.set_xlim(a.step_min, a.step_max)

    for ax in axes[2:]:
        ax.set_xlabel(r"step $t$ (the pair $t \to t+1$)", fontsize=11)

    axes[0].legend(fontsize=9, loc="upper right")
    fig.suptitle(
        r"Step-to-step distances, $21\times21$, $\chi=20$"
        "\n(dotted line: the jump, the pair $24 \\to 25$)",
        fontsize=11
    )
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
