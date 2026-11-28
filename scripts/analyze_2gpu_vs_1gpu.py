#!/usr/bin/env python3
"""
analyze_2gpu_vs_1gpu.py — Systematic 2GPU vs 1GPU comparison.

Decomposes the total error into:
  D_chi(v,t)   = n(chi_hi,v,t) - n(chi_lo,v,t)      chi truncation effect
  D_arch(v,t)  = n_2GPU(chi,v,t) - n_1GPU(chi,v,t)   split artifact at same chi
  D_total(v,t) = n_2GPU(chi_hi) - n_1GPU(chi_lo)      combined

Expected log files (logs/chi_sweep/ and logs/exp2_wavefront/):
  1gpu_chi20_s40.log   1gpu_chi40_s40.log   1gpu_chi60_s40.log
  2gpu_chi20_s40.log   2gpu_chi40_s40.log   2gpu_chi60_s40.log
  2gpu_chi70_s40_bpmax200.log

Usage:
  python3 scripts/analyze_2gpu_vs_1gpu.py [--step N] [--col C] [--mode arch|chi|frontier]
"""
import re, os, sys, argparse, math
from collections import defaultdict

NX, NY = 11, 11
LOG_ROOT = '/scratch/MPF/CppSim/logs'

LOGS = {
    ('1gpu', 10): f'{LOG_ROOT}/chi_sweep/1gpu_chi10_s40.log',
    ('1gpu', 20): f'{LOG_ROOT}/chi_sweep/1gpu_chi20_s40.log',
    ('1gpu', 30): f'{LOG_ROOT}/chi_sweep/1gpu_chi30_s40.log',
    ('1gpu', 40): f'{LOG_ROOT}/chi_sweep/1gpu_chi40_s40.log',
    ('1gpu', 50): f'{LOG_ROOT}/chi_sweep/1gpu_chi50_s40.log',
    ('1gpu', 60): f'{LOG_ROOT}/chi_sweep/1gpu_chi60_s40.log',
    ('2gpu', 10): f'{LOG_ROOT}/chi_sweep/2gpu_chi10_s40.log',
    ('2gpu', 20): f'{LOG_ROOT}/chi_sweep/2gpu_chi20_s40.log',
    ('2gpu', 30): f'{LOG_ROOT}/chi_sweep/2gpu_chi30_s40.log',
    ('2gpu', 40): f'{LOG_ROOT}/chi_sweep/2gpu_chi40_s40.log',
    ('2gpu', 50): f'{LOG_ROOT}/chi_sweep/2gpu_chi50_s40.log',
    ('2gpu', 60): f'{LOG_ROOT}/chi_sweep/2gpu_chi60_s40.log',
    ('2gpu', 70): f'{LOG_ROOT}/exp_ct70/2gpu_chi70_s40_partial.log',  # steps 1-14, partial
}

def site_pos(r, c):
    """PAULI_NL array index for global site (r,c) in 11x11 2GPU layout."""
    return r * NX + c if r <= 5 else 55 + (r - 5) * NX + c

def parse_log(path):
    """Return {step: [121 floats]} and {step: C_nl}."""
    pauli, cnl = {}, {}
    if not path or not os.path.exists(path):
        return pauli, cnl
    with open(path) as f:
        for line in f:
            if line.startswith('PAULI_NL '):
                p = line.split()
                step = int(p[1])
                pauli[step] = list(map(float, p[2:]))
            elif line.startswith('C_NL'):
                p = line.split()
                cnl[int(p[1])] = float(p[2])
            elif line.startswith('STEP') and 'C_nl' in line:
                m = re.search(r'STEP (\d+).*C_nl ([+-][\d.]+)', line)
                if m: cnl[int(m.group(1))] = float(m.group(2))
    return pauli, cnl

def rms(vals): return math.sqrt(sum(v*v for v in vals) / len(vals)) if vals else 0.0
def max_abs(vals): return max(abs(v) for v in vals) if vals else 0.0

def diff_profiles(p1, p2, steps):
    """Compute per-step max|diff| and rms|diff| over all 121 sites."""
    result = {}
    for s in steps:
        if s not in p1 or s not in p2: continue
        d = [p1[s][i] - p2[s][i] for i in range(min(len(p1[s]), len(p2[s])))]
        result[s] = {'max': max_abs(d), 'rms': rms(d), 'diff': d}
    return result

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['arch','chi','frontier','ct','all'], default='all')
    ap.add_argument('--col',  type=int, default=5)
    ap.add_argument('--step', type=int, default=None, help='Show single step detail')
    args = ap.parse_args()

    # Load all available logs
    data = {}
    for key, path in LOGS.items():
        p, c = parse_log(path)
        if p:
            data[key] = {'pauli': p, 'cnl': c}
            print(f'  Loaded {key}: {max(p.keys())} steps')
        else:
            print(f'  Missing: {key} ({path})')
    print()

    # ── Mode: arch — 2GPU vs 1GPU at same chi ────────────────────────────────
    if args.mode in ('arch', 'all'):
        print('=' * 65)
        print('ARCHITECTURE COMPARISON: 2GPU - 1GPU at same chi')
        print('Isolates pure split artifact (Trotter asymmetry + interleaved BP)')
        print('=' * 65)
        for chi in [20, 40, 60]:
            k1, k2 = ('1gpu', chi), ('2gpu', chi)
            if k1 not in data or k2 not in data: continue
            p1, p2 = data[k1]['pauli'], data[k2]['pauli']
            common = sorted(set(p1) & set(p2))
            diffs = diff_profiles(p1, p2, common)
            if not diffs: continue
            print(f'\n  chi={chi}: {len(common)} steps compared')
            print(f'  {"Step":>5}  {"max|D|":>10}  {"rms|D|":>10}  '
                  f'{"D(row4,5)":>12}  {"D(row5,5)":>12}  {"D(row6,5)":>12}  C_nl_diff')
            for s in common:
                d = diffs[s]['diff']
                c1 = data[k1]['cnl'].get(s, float('nan'))
                c2 = data[k2]['cnl'].get(s, float('nan'))
                dc = c2 - c1 if not (math.isnan(c1) or math.isnan(c2)) else float('nan')
                p4 = d[site_pos(4, args.col)] if len(d) > site_pos(4, args.col) else 0
                p5 = d[site_pos(5, args.col)] if len(d) > site_pos(5, args.col) else 0
                p6 = d[site_pos(6, args.col)] if len(d) > site_pos(6, args.col) else 0
                print(f'  {s:>5}  {diffs[s]["max"]:>10.2e}  {diffs[s]["rms"]:>10.2e}  '
                      f'{p4:>+12.6f}  {p5:>+12.6f}  {p6:>+12.6f}  {dc:>+8.4f}')

    # ── Mode: chi — chi convergence within 2GPU ───────────────────────────────
    if args.mode in ('chi', 'all'):
        print()
        print('=' * 65)
        print('CHI CONVERGENCE: n(v,t) change as chi increases (2GPU)')
        print('=' * 65)
        chi_pairs = [(10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70)]
        for c_lo, c_hi in chi_pairs:
            k_lo, k_hi = ('2gpu', c_lo), ('2gpu', c_hi)
            if k_lo not in data or k_hi not in data: continue
            p_lo, p_hi = data[k_lo]['pauli'], data[k_hi]['pauli']
            common = sorted(set(p_lo) & set(p_hi))
            diffs = diff_profiles(p_lo, p_hi, common)
            if not diffs: continue
            print(f'\n  chi {c_lo}→{c_hi}: {len(common)} steps')
            print(f'  {"Step":>5}  {"max|Δn|":>10}  {"rms|Δn|":>10}  C_nl_lo      C_nl_hi')
            for s in common:
                c_lo_v = data[k_lo]['cnl'].get(s, float('nan'))
                c_hi_v = data[k_hi]['cnl'].get(s, float('nan'))
                print(f'  {s:>5}  {diffs[s]["max"]:>10.2e}  {diffs[s]["rms"]:>10.2e}  '
                      f'{c_lo_v:>+9.6f}  {c_hi_v:>+9.6f}')

    # ── Mode: frontier — near-cut vs far-cut comparison ───────────────────────
    if args.mode in ('frontier', 'all'):
        print()
        print('=' * 65)
        print('FRONTIER ANALYSIS: near-cut (rows 4,6) vs far-cut (rows 1,9)')
        print('2GPU - 1GPU at chi=60 for symmetric site pairs')
        print('=' * 65)
        k1, k2 = ('1gpu', 60), ('2gpu', 60)
        if k1 in data and k2 in data:
            p1, p2 = data[k1]['pauli'], data[k2]['pauli']
            common = sorted(set(p1) & set(p2))
            pairs = [(1, 9, 'far'), (2, 8, 'mid'), (3, 7, 'near-mid'), (4, 6, 'near-cut')]
            print(f'  {"Step":>5}', end='')
            for r, rm, label in pairs:
                print(f'  {label:>12}', end='')
            print()
            for s in common:
                print(f'  {s:>5}', end='')
                for r, rm, _ in pairs:
                    # D_arch for top vs D_arch for bottom (should be same if no split bias)
                    d_top = p2[s][site_pos(r, 5)] - p1[s][site_pos(r, 5)]
                    d_bot = p2[s][site_pos(rm, 5)] - p1[s][site_pos(rm, 5)]
                    # Asymmetry: d_top should equal d_bot if split is symmetric
                    asym = d_top - d_bot
                    print(f'  {asym:>+12.6f}', end='')
                print()

    # ── Mode: ct — C(t) comparison ────────────────────────────────────────────
    if args.mode in ('ct', 'all'):
        print()
        print('=' * 65)
        print('C(t) COMPARISON: sign pattern and chi convergence')
        print('=' * 65)
        chis = [20, 40, 60, 70]
        available = [(chi, arch) for chi in chis for arch in ['1gpu', '2gpu']
                     if (arch, chi) in data and data[(arch, chi)]['cnl']]
        if available:
            print(f'  {"Step":>5}', end='')
            for chi, arch in available:
                print(f'  {arch}_{chi:>3}', end='')
            print()
            max_step = max(max(data[(a,c)]['cnl']) for a,c in available)
            for s in range(1, max_step+1):
                exp_sign = '-' if s % 2 == 1 else '+'
                print(f'  {s:>5} ({exp_sign})', end='')
                for chi, arch in available:
                    v = data[(arch, chi)]['cnl'].get(s, float('nan'))
                    act = '-' if v < 0 else '+' if v > 0 else '0'
                    flag = '' if math.isnan(v) or act == exp_sign else '!'
                    print(f'  {v:>+8.4f}{flag}', end='')
                print()

    print('\nDone.')

if __name__ == '__main__':
    main()
