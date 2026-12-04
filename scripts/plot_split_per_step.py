#!/usr/bin/env python3
"""Time of every step, 21x11 lattice, three cards against two (generated split programs).

Run from the repo root:  python3 scripts/plot_split_per_step.py [out.png]
Runs: --svd=gram64 --qr=cholesky64 --streams=2 --observables=ct, 40 steps, centre 116.
Solid: whole step (gates + BP for C(t) + C(t) product). Dashed: gates only.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/kstrip/"
RUNS = [("two cards (strips of 12, 10 rows)", "k2", "#2a78d6"),
        ("three cards (strips of 8, 7, 8 rows)", "k3", "#eb6834")]
CHIS = [40, 60]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def read(path):
    steps, gates, total = [], [], []
    for line in open(path):
        q = line.split()
        if q and q[0] == "TIME" and len(q) >= 16:
            T = {q[i]: float(q[i + 1]) for i in range(2, len(q), 2)}
            steps.append(int(q[1])); gates.append(T["gates"])
            total.append(T["gates"] + T["ct_bp"] + T["ct_prod"])
    return steps, gates, total


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else R + "21x11_time_per_step.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), facecolor=SURFACE)
    for ax, chi in zip(axes, CHIS):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ymax = 0
        for name, k, col in RUNS:
            st, g, t = read(f"{R}21x11_{k}_chi{chi}_mixed_lanes2_ct.log")
            ax.plot(st, t, color=col, linewidth=2)
            ax.plot(st, g, color=col, linewidth=1.6, linestyle=(0, (4, 2)))
            ax.text(st[-1] + 0.6, t[-1], f"{t[-1]:.0f} s", color=INK2, fontsize=9, va="center")
            ax.text(st[-1] + 0.6, g[-1], f"{g[-1]:.0f} s", color=MUTED, fontsize=9, va="center")
            ymax = max(ymax, max(t))
        ax.set_xlim(1, 44)
        ax.set_ylim(0, ymax * 1.08)
        ax.set_xlabel("step", color=INK2, fontsize=10)
        ax.set_title(f"χ = {chi}", color=INK, fontsize=11, loc="left")
    axes[0].set_ylabel("seconds per step", color=INK2, fontsize=10)
    h = [plt.Line2D([0], [0], color=c, linewidth=2) for _, _, c in RUNS]
    h += [plt.Line2D([0], [0], color=MUTED, linewidth=2), plt.Line2D([0], [0], color=MUTED, linewidth=1.6, linestyle=(0, (4, 2)))]
    axes[0].legend(h, [n for n, _, _ in RUNS] + ["whole step: gates + BP for C(t) + product", "gates only"],
                   loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("21×11 lattice (231 qubits) on MI100 cards: time of every step, two cards against three\n"
                 "Generated split programs, mixed-precision SVD and QR, two colour lanes per card, C(t) every step",
                 color=INK, fontsize=12, x=0.065, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
