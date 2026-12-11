#!/usr/bin/env python3
"""11x11, one card, source at the center, 40 steps, chi = 20 ... 60: the Pauli-weight map by
the chi BP (squared network) and by the chi x chi BP (double layer) on the same tensors.
Left: mean of the map against the step (dashed: chi BP, solid: chi x chi BP).
Right: largest difference between the two maps at a site.
Neither jumps; they separate after about 20 steps.

Run from the repo root:  python3 scripts/plot_11x11_two_bps.py [out.png] [chis, e.g. 20,30,40,50,60]
Default: chi = 20 ... 60 (the figure of Section 5). For chi = 50 and 60 the chi x chi BP run is
the one on three streams (..._full_s3.log); the streams change the maps by less than 1e-5.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "logs/repro_fixed/normbp/"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLS = {20: "#2a78d6", 30: "#eb6834", 40: "#eda100", 50: "#8a5cd6", 60: "#1baf7a"}


def maps(fname):
    out = {}
    for line in open(R + fname, errors="replace"):
        if line.startswith("PAULI_NLOC "):
            q = line.split()
            out[int(q[1])] = np.array(q[2:], float)
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("step", color=INK2, fontsize=10)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "papers/review/figs/11x11_two_bps.png"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), facecolor=SURFACE)
    style(a1); style(a2)
    print("chi  largest site difference in steps 1-10, 1-20, 1-40;  mean at step 40: chi BP, chi x chi BP;  "
          "largest change of the mean in one step: chi BP, chi x chi BP")
    import os
    chis = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [20, 30, 40, 50, 60]
    for chi in chis:
        col = COLS[chi]
        a = maps(f"11x11_k1_chi{chi}_c5_5_chi.log")
        fb = f"11x11_k1_chi{chi}_c5_5_full.log"
        b = maps(fb if os.path.exists(R + fb) else f"11x11_k1_chi{chi}_c5_5_full_s3.log")
        t = [k for k in sorted(a) if k in b]
        ma = np.array([a[k].mean() for k in t]); mb = np.array([b[k].mean() for k in t])
        d = np.array([abs(a[k] - b[k]).max() for k in t])
        a1.plot(t, ma, color=col, linewidth=2, linestyle=(0, (4, 2)))
        a1.plot(t, mb, color=col, linewidth=2)
        a1.annotate(f"$\\chi={chi}$", (t[-1], mb[-1]), xytext=(4, {60: 5, 50: -4}.get(chi, 0)), textcoords="offset points",
                    fontsize=9, color=INK2, va="center")
        a2.plot(t, d, color=col, linewidth=2)
        a2.annotate(f"$\\chi={chi}$", (t[-1], d[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=9, color=INK2, va="center")
        print(f"{chi}   {d[:10].max():.3f} {d[:20].max():.3f} {d.max():.3f};  {ma[-1]:.4f} {mb[-1]:.4f};  "
              f"{abs(np.diff(ma)).max():.4f} {abs(np.diff(mb)).max():.4f}")
    a1.plot([], [], color=INK2, linewidth=2, linestyle=(0, (4, 2)), label=r"$\chi$ BP")
    a1.plot([], [], color=INK2, linewidth=2, label=r"$\chi\times\chi$ BP")
    a1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    a1.set_ylabel("mean of $n(v,t)$ over the sites", color=INK2, fontsize=10)
    a1.set_title("$11\\times11$, source at the center", color=INK, fontsize=11, loc="left")
    a2.set_ylabel("largest difference at a site", color=INK2, fontsize=10)
    a2.set_title("$\\chi$ BP against $\\chi\\times\\chi$ BP", color=INK, fontsize=11, loc="left")
    for ax in (a1, a2):
        ax.set_xlim(0, 44)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
