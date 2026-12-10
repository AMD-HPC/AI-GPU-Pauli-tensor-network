#!/usr/bin/env python3
"""
plot_nloc_lmap.py — Spatial maps of L(v,t) = ln(n_2GPU(v,t) / n_1GPU(v,t)).

Top row: L on the lattice for each chosen cycle (common symmetric-log color
scale, red = 2GPU larger, blue = 2GPU smaller, gray = below --floor on either run).
Bottom row: log10 n_1GPU for the same cycles, to show where the wave is.
The dashed line marks the cut (below --cut-row, the last row owned by GPU0);
the black dot marks the center site. Row 0 is at the top.

Usage (from CppSim root):
    python3 -I scripts/plot_nloc_lmap.py \\
        --log1 logs/clean2gpu/B_1gpu_chi40_s12.log \\
        --log2 logs/clean2gpu/B_2gpu_chi40_s12.log \\
        --cycles 2 4 8 9 10 --out logs/clean2gpu/B_Lmap.png
"""

import argparse
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, LogNorm
import numpy as np


def parse(path, state):
    key = f'PAULI_{state} '
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith(key):
                p = line.split()
                out[int(p[1])] = np.array([float(x) for x in p[2:]])
    if not out:
        sys.exit(f"no PAULI_{state} lines in {path}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--log1', required=True, help='1GPU log (reference)')
    ap.add_argument('--log2', required=True, help='2GPU log')
    ap.add_argument('--cycles', type=int, nargs='+', default=[2, 4, 8, 9, 10])
    ap.add_argument('--nx', type=int, default=11)
    ap.add_argument('--ny', type=int, default=11)
    ap.add_argument('--cut-row', type=int, default=5)
    ap.add_argument('--center', type=int, default=60)
    ap.add_argument('--state', default='NLOC')
    ap.add_argument('--floor', type=float, default=1e-6)
    ap.add_argument('--linthresh', type=float, default=1e-6,
                    help='|L| below this is drawn on a linear scale (near white)')
    ap.add_argument('--title', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    L1, L2 = parse(a.log1, a.state), parse(a.log2, a.state)
    ns = a.nx * a.ny
    cyc = [t for t in a.cycles if t in L1 and t in L2]
    missing = sorted(set(a.cycles) - set(cyc))
    if missing:
        print(f"cycles not in both logs, skipped: {missing}")
    if not cyc:
        sys.exit("no cycles to plot")

    Ls, Ns = [], []
    for t in cyc:
        n1, n2 = L1[t], L2[t]
        if len(n1) != ns or len(n2) != ns:
            sys.exit(f"t={t}: expected {ns} sites, got {len(n1)}/{len(n2)}")
        ok = (n1 > a.floor) & (n2 > a.floor)
        L = np.full(ns, np.nan)
        L[ok] = np.log(n2[ok] / n1[ok])
        Ls.append(L.reshape(a.ny, a.nx))
        N = np.where(n1 > 0, n1, np.nan)
        Ns.append(N.reshape(a.ny, a.nx))

    vmax = max(np.nanmax(np.abs(L)) for L in Ls)
    vmax = max(vmax, 10 * a.linthresh)
    lnorm = SymLogNorm(linthresh=a.linthresh, vmin=-vmax, vmax=vmax, base=10)
    nmin = max(a.floor, min(np.nanmin(N) for N in Ns))
    nnorm = LogNorm(vmin=nmin, vmax=1.0)

    cmapL = plt.get_cmap('RdBu_r').copy(); cmapL.set_bad('#d9d9d9')
    cmapN = plt.get_cmap('viridis').copy(); cmapN.set_bad('#d9d9d9')

    k = len(cyc)
    fig, ax = plt.subplots(2, k, figsize=(3.1 * k + 1.4, 6.6), squeeze=False,
                           constrained_layout=True)
    cr, cc = divmod(a.center, a.nx)
    for j, t in enumerate(cyc):
        L, N = Ls[j], Ns[j]
        imL = ax[0, j].imshow(L, cmap=cmapL, norm=lnorm, interpolation='nearest')
        imN = ax[1, j].imshow(N, cmap=cmapN, norm=nnorm, interpolation='nearest')
        mx = np.nanmax(np.abs(L))
        med = np.nanmedian(L)
        ax[0, j].set_title(f"t = {t}\nmax|L| {mx:.1e}   median {med:+.1e}", fontsize=9)
        ax[1, j].set_title(f"t = {t}: log10 n_1GPU", fontsize=9)
        for r in (0, 1):
            ax[r, j].axhline(a.cut_row + 0.5, color='k', ls='--', lw=1)
            ax[r, j].plot(cc, cr, 'o', ms=4, color='k')
            ax[r, j].set_xticks(range(0, a.nx, 2))
            ax[r, j].set_yticks(range(0, a.ny, 2))
            ax[r, j].tick_params(labelsize=7)
        ax[1, j].set_xlabel('col', fontsize=8)
    ax[0, 0].set_ylabel('row  (GPU0 above dashed line)', fontsize=8)
    ax[1, 0].set_ylabel('row', fontsize=8)

    cb = fig.colorbar(imL, ax=ax[0, :], shrink=0.9, pad=0.01)
    cb.set_label('L = ln(n_2GPU / n_1GPU)', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb2 = fig.colorbar(imN, ax=ax[1, :], shrink=0.9, pad=0.01)
    cb2.set_label('n_1GPU (n_loc)', fontsize=8)
    cb2.ax.tick_params(labelsize=7)

    fig.suptitle(a.title or f"2GPU vs 1GPU, {a.state}: {a.log2.split('/')[-1]}",
                 fontsize=11)
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")
    for t, L in zip(cyc, Ls):
        i = np.nanargmax(np.abs(L))
        r, c = divmod(i, a.nx)
        print(f"t={t:>2}  sites {np.sum(~np.isnan(L)):>3}  median {np.nanmedian(L):+.2e}  "
              f"max|L| {np.nanmax(np.abs(L)):.2e} at (row {r}, col {c})")


if __name__ == '__main__':
    main()
