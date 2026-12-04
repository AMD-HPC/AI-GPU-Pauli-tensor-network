#!/usr/bin/env python3
"""Two cards, one lane against two lanes per card: seconds per step by phase (steps 26-40).

Run from the repo root:  python3 -I scripts/plot_lanes_twocards.py [out.png]
Both mixed-precision routines (--svd=gram64 --qr=cholesky64), C(t) only, 11x11 lattice.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/"
ONE, TWO = R + "stage_b_mixed/twocards_ct_chi{c}.log", R + "lanes/twocards_lanes2_ct_chi{c}.log"
NEW = R + "ct_opt/twocards_lanes2_ctopt_chi{c}.log"   # two lanes, one-pass C(t) code
CHIS = [40, 60, 70]
PH = [("gates", "gates", "#2a78d6"), ("ct_bp", "BP for C(t)", "#eb6834"), ("ct_prod", "C(t) product", "#1baf7a")]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def phases(path, lo=26, hi=40):
    acc, n = {}, 0
    for line in open(path):
        q = line.split()
        if q and q[0] == "TIME" and len(q) >= 16 and lo <= int(q[1]) <= hi:
            T = {q[i]: float(q[i + 1]) for i in range(2, len(q), 2)}
            for k, _, _ in PH:
                acc[k] = acc.get(k, 0.0) + T[k]
            n += 1
    return {k: v / n for k, v in acc.items()}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else R + "lanes/twocards_lanes_by_phase.png"
    fig, ax = plt.subplots(figsize=(9.6, 5.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    w, xt, xl = 0.26, [], []
    for i, chi in enumerate(CHIS):
        for j, (pat, name) in enumerate(((ONE, "1 lane"), (TWO, "2 lanes"), (NEW, "2 lanes,\none-pass C(t)"))):
            T = phases(pat.format(c=chi))
            x, base = i + (j - 1.0) * (w + 0.04), 0.0
            for k, _, col in PH:
                ax.bar(x, T[k], w, bottom=base, color=col, edgecolor=SURFACE, linewidth=2)
                if T[k] > 6:
                    ax.text(x, base + T[k] / 2, f"{T[k]:.1f}", ha="center", va="center", color="white", fontsize=9)
                base += T[k]
            ax.text(x, base + 2, f"{base:.1f} s", ha="center", va="bottom", color=INK, fontsize=10)
            xt.append(x)
            xl.append(f"{name}\nχ={chi}" if j == 1 else name)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, color=INK2, fontsize=8)
    ax.set_ylabel("seconds per step (steps 26–40)", color=INK2, fontsize=10)
    ax.set_ylim(0, 150)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PH]
    ax.legend(h, [n for _, n, _ in PH], loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)
    ax.set_title("Two MI100 cards, 11×11 lattice: where the step time goes\n"
                 "Mixed-precision SVD and QR, C(t) only. Lanes act on the gates; the one-pass code on C(t)",
                 color=INK, fontsize=12, loc="left", pad=10)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
