#!/usr/bin/env python3
"""
analyze_2gpu_bias.py — Is the 2GPU-vs-1GPU difference in n(v,t) one scalar per side?

Compares PAULI_<state> lines from a 1GPU log and a 2GPU log of the same run
(same lattice, center, chi, steps). For every cycle t and active site v:

    r(v,t) = ln( n_2GPU(v,t) / n_1GPU(v,t) )

and reports three things:

  1. Per-cycle stats of r on the GPU0 side, the cut row, and the GPU1 side, plus
     the residual spread after removing ONE scalar per side. Small residual means
     the bias is a per-side normalization (e.g. sum_u f_u over a half-domain not
     equal to its site count when the Vidal gauge is not exactly canonical), not a
     localized BP or truncation error.
  2. r against log10 n_1GPU, binned, separately per side. If GPU0 and GPU1 sites
     follow the same curve, the extra GPU0 bias tracks the (faster up-left) wave,
     not the GPU0 code path.
  3. r against wave age (t - first cycle where n_1GPU > --thr-arr), per side.

Why it matters: PAULI_NL logs each site's SHARE of the total weight,
    nid[v] = (w_X + w_Y + w_Z)_v / sum_u (w_I + w_X + w_Y + w_Z)_u
(see Measures::compute_pauli_profile). A 2GPU half divides by its own sum, and the
binary multiplies by RECT_6X11_NY/TOTAL_NY = 6/11, which is exact only if every
site's local weight f_u is equal.

Site layout: both logs are global row-major, row = i // nx, col = i % nx, row 0
first. The 2GPU binary prints GPU0 rows 0..cut_row, then GPU1 rows cut_row+1..ny-1.

Values are printed with %.7f (resolution 1e-7), so the default --floor 1e-5 keeps
the print-rounding error under ~1%. Lower it to look at the far tail, at your own risk.

Pure Python 3, no dependencies (matplotlib optional for --plot).

Usage (from CppSim root):
    python3 -I scripts/analyze_2gpu_bias.py \\
        --log1 logs/chi_sweep/1gpu_chi40_s40.log \\
        --log2 logs/chi_sweep/2gpu_chi40_s40.log \\
        [--nx 11 --ny 11 --cut-row 5] [--state NL] [--floor 1e-5] \\
        [--cycles 1 12] [--csv out.csv] [--plot out.png]
"""

import argparse
import math
import statistics as st
import sys


def parse_pauli(path, state):
    key = f'PAULI_{state}'
    out = {}
    with open(path) as f:
        for line in f:
            if not line.startswith(key + ' '):
                continue
            p = line.split()
            out[int(p[1])] = [float(x) for x in p[2:]]
    if not out:
        sys.exit(f"no {key} lines in {path}")
    return out


def stats(xs):
    if not xs:
        return None
    med = st.median(xs)
    sd = st.pstdev(xs) if len(xs) > 1 else 0.0
    return len(xs), st.fmean(xs), med, sd


def fmt(s):
    if s is None:
        return f"{'—':>4} {'':>8} {'':>8} {'':>7}"
    n, mean, med, sd = s
    return f"{n:>4d} {mean:>+8.4f} {med:>+8.4f} {sd:>7.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--log1', required=True, help='1GPU log (reference)')
    ap.add_argument('--log2', required=True, help='2GPU log')
    ap.add_argument('--nx', type=int, default=11)
    ap.add_argument('--ny', type=int, default=11)
    ap.add_argument('--cut-row', type=int, default=5,
                    help='last row owned by GPU0 (default 5 for 11x11)')
    ap.add_argument('--state', default='NL')
    ap.add_argument('--floor', type=float, default=1e-5,
                    help='site is active if both n1 and n2 exceed this')
    ap.add_argument('--thr-arr', type=float, default=1e-4,
                    help='arrival threshold on n_1GPU for wave age')
    ap.add_argument('--cycles', type=int, nargs=2, metavar=('T0', 'T1'))
    ap.add_argument('--csv', help='write per-site rows here')
    ap.add_argument('--plot', help='PNG with r vs log10 n1 and r vs age')
    a = ap.parse_args()

    L1, L2 = parse_pauli(a.log1, a.state), parse_pauli(a.log2, a.state)
    ns = a.nx * a.ny
    for name, L in (('log1', L1), ('log2', L2)):
        bad = {t: len(v) for t, v in L.items() if len(v) != ns}
        if bad:
            sys.exit(f"{name}: expected {ns} sites, got {bad} — check --nx/--ny")

    steps = sorted(set(L1) & set(L2))
    if a.cycles:
        steps = [t for t in steps if a.cycles[0] <= t <= a.cycles[1]]
    if not steps:
        sys.exit("no common cycles")

    def side(v):
        r = v // a.nx
        if r == a.cut_row:
            return 'cut'
        return 'gpu0' if r < a.cut_row else 'gpu1'

    # arrival cycle per site (1GPU reference, all logged cycles)
    t_arr = {}
    for t in sorted(L1):
        for v, x in enumerate(L1[t]):
            if v not in t_arr and x > a.thr_arr:
                t_arr[v] = t

    rows = []  # (t, v, row, col, side, n1, n2, r, age)
    for t in steps:
        for v in range(ns):
            n1, n2 = L1[t][v], L2[t][v]
            if n1 > a.floor and n2 > a.floor:
                age = t - t_arr[v] if v in t_arr else None
                rows.append((t, v, v // a.nx, v % a.nx, side(v), n1, n2,
                             math.log(n2 / n1), age))

    print(f"1GPU: {a.log1}\n2GPU: {a.log2}")
    print(f"{a.nx}x{a.ny}, GPU0 rows 0..{a.cut_row - 1}, cut row {a.cut_row} "
          f"(owned by GPU0, shown apart), GPU1 rows {a.cut_row + 1}..{a.ny - 1};  "
          f"state {a.state};  "
          f"floor {a.floor:g}\n")
    print("r = ln(n_2GPU/n_1GPU).  Columns: count  mean  median  std")
    print("resid = std of r after subtracting one median per side (gpu0, cut, gpu1)")
    print("glob  = std of r after subtracting one median for the whole lattice\n")
    hdr = (f"{'t':>3} | {'GPU0 side':^30} | {'cut row':^30} | "
           f"{'GPU1 side':^30} | {'resid':>6} {'glob':>6}  {'sum1':>8} {'sum2':>8}")
    print(hdr)
    print('-' * len(hdr))

    per_t = {}
    for t in steps:
        rt = [x for x in rows if x[0] == t]
        by = {s: [x[7] for x in rt if x[4] == s] for s in ('gpu0', 'cut', 'gpu1')}
        S = {s: stats(by[s]) for s in by}
        allr = [x[7] for x in rt]
        resid = [x[7] - S[x[4]][2] for x in rt]
        g = st.median(allr) if allr else 0.0
        rs = st.pstdev(resid) if len(resid) > 1 else 0.0
        gs = st.pstdev([x - g for x in allr]) if len(allr) > 1 else 0.0
        s1, s2 = sum(L1[t]), sum(L2[t])
        per_t[t] = (S, rs, gs)
        print(f"{t:>3} | {fmt(S['gpu0'])} | {fmt(S['cut'])} | {fmt(S['gpu1'])} | "
              f"{rs:>6.4f} {gs:>6.4f}  {s1:>8.5f} {s2:>8.5f}")

    # r vs log10 n1, per side (all selected cycles pooled)
    print("\nr vs log10 n_1GPU (pooled over cycles).  Same curve on both sides "
          "=> the bias follows the wave, not the GPU.")
    print(f"{'log10 n1':>12} | {'GPU0: n  median':>18} | {'cut: n  median':>18} | "
          f"{'GPU1: n  median':>18}")
    lo = math.floor(math.log10(a.floor))
    bins = {}
    for x in rows:
        b = math.floor(math.log10(x[5]) * 2) / 2  # half-decade bins
        bins.setdefault(b, {'gpu0': [], 'cut': [], 'gpu1': []})[x[4]].append(x[7])
    for b in sorted(bins):
        if b < lo:
            continue
        cells = []
        for s in ('gpu0', 'cut', 'gpu1'):
            xs = bins[b][s]
            cells.append(f"{len(xs):>5d} {st.median(xs):>+10.4f}" if xs
                         else f"{'0':>5} {'—':>10}")
        print(f"[{b:+5.1f},{b + 0.5:+5.1f}) | " + " | ".join(f"{c:>18}" for c in cells))

    # r vs wave age, per side
    print(f"\nr vs wave age = t - t_arrival (n_1GPU > {a.thr_arr:g}), pooled over cycles.")
    print(f"{'age':>4} | {'GPU0: n  median':>18} | {'cut: n  median':>18} | "
          f"{'GPU1: n  median':>18}")
    ages = {}
    for x in rows:
        if x[8] is not None:
            ages.setdefault(x[8], {'gpu0': [], 'cut': [], 'gpu1': []})[x[4]].append(x[7])
    for g in sorted(ages):
        cells = []
        for s in ('gpu0', 'cut', 'gpu1'):
            xs = ages[g][s]
            cells.append(f"{len(xs):>5d} {st.median(xs):>+10.4f}" if xs
                         else f"{'0':>5} {'—':>10}")
        print(f"{g:>4d} | " + " | ".join(f"{c:>18}" for c in cells))

    if a.csv:
        with open(a.csv, 'w') as f:
            f.write("t,site,row,col,side,n1,n2,r,age\n")
            for x in rows:
                f.write(",".join("" if v is None else str(v) for v in x) + "\n")
        print(f"\nper-site rows written to {a.csv}")

    if a.plot:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available — skipping plot")
            return
        col = {'gpu0': 'tab:blue', 'cut': 'tab:gray', 'gpu1': 'tab:orange'}
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for s in ('gpu0', 'cut', 'gpu1'):
            xs = [x for x in rows if x[4] == s]
            ax[0].scatter([math.log10(x[5]) for x in xs], [x[7] for x in xs],
                          s=6, alpha=0.4, color=col[s], label=s)
            xa = [x for x in xs if x[8] is not None]
            ax[1].scatter([x[8] for x in xa], [x[7] for x in xa],
                          s=6, alpha=0.4, color=col[s], label=s)
            ax[2].plot(steps, [per_t[t][0][s][2] if per_t[t][0][s] else float('nan')
                               for t in steps], 'o-', color=col[s], label=f'{s} median')
        ax[2].plot(steps, [per_t[t][1] for t in steps], 'k--', label='resid std (1 scalar/side)')
        ax[0].set_xlabel('log10 n_1GPU'); ax[0].set_ylabel('ln(n_2GPU / n_1GPU)')
        ax[1].set_xlabel('wave age (cycles since arrival)')
        ax[2].set_xlabel('cycle t')
        for k in ax:
            k.axhline(0, color='k', lw=0.5); k.grid(alpha=0.3); k.legend(fontsize=8)
        fig.suptitle(f'2GPU vs 1GPU bias — {a.nx}x{a.ny}, cut row {a.cut_row}')
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print(f"plot written to {a.plot}")


if __name__ == '__main__':
    main()
