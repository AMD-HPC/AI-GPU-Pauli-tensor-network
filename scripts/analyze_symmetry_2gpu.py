#!/usr/bin/env python3
"""
analyze_symmetry_2gpu.py — Spatial asymmetry analysis for 2GPU wavefront.

Computes D(r,c,t) = n_2gpu(r,c,t) - n_2gpu(10-r,c,t) for symmetric site pairs
across the horizontal cut (between rows 5 and 6 for 11x11 center=(5,5)).

For 1GPU this would be ~0 (approximate C4 symmetry of the Hamiltonian).
For 2GPU the stale-row-5 Trotter asymmetry + interleaved BP approximation
introduce a bias that can be measured in the spatial domain.

Also compares 2GPU vs 1GPU at the same chi for sites near/far from the cut.

PAULI_NL layout (11x11 center at row5):
  Positions 0-65:   GPU0 real sites (global rows 0-5, all cols)
  Positions 66-120: GPU1 local sites 11-65 (global rows 6-10, all cols)

  Global site (r,c):
    r in 0-5:  position = r*11 + c
    r in 6-10: position = 66 + (r-5)*11 + c - 11 = 55 + (r-5)*11 + c

Usage:
  python3 scripts/analyze_symmetry_2gpu.py \\
      --log2gpu logs/exp2_wavefront/2gpu_chi60_s40.log \\
      [--log1gpu logs/exp0_validation/1gpu_chi60_s3.log]
"""
import re, os, sys, argparse
import math

NX, NY = 11, 11

def site_pos(r, c):
    """PAULI_NL array index for global site (r, c)."""
    if r <= 5:
        return r * NX + c
    else:
        return 55 + (r - 5) * NX + c

def parse_pauli(path):
    data = {}
    if not path or not os.path.exists(path):
        return data
    with open(path) as f:
        for line in f:
            if line.startswith('PAULI_NL '):
                parts = line.split()
                step = int(parts[1])
                data[step] = list(map(float, parts[2:]))
    return data

def parse_cnl(path):
    data = {}
    if not path or not os.path.exists(path):
        return data
    with open(path) as f:
        for line in f:
            if line.startswith('C_NL'):
                parts = line.split()
                step = int(parts[1])
                data[step] = float(parts[2])
            elif line.startswith('STEP') and 'C_nl' in line:
                # 1GPU format: STEP N  C_nl V  ...
                m = re.search(r'STEP (\d+).*C_nl ([+-][\d.]+)', line)
                if m:
                    data[int(m.group(1))] = float(m.group(2))
    return data

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--log2gpu', required=True,  help='2GPU PAULI_NL log')
    p.add_argument('--log1gpu', default=None,   help='1GPU PAULI_NL log (reference)')
    p.add_argument('--col',     type=int, default=5, help='Column to analyze (default=5=center col)')
    args = p.parse_args()

    p2 = parse_pauli(args.log2gpu)
    p1 = parse_pauli(args.log1gpu) if args.log1gpu else {}
    c2 = parse_cnl(args.log2gpu)
    c1 = parse_cnl(args.log1gpu) if args.log1gpu else {}

    col = args.col
    n_steps = max(p2.keys()) if p2 else 0

    # Symmetric pairs across the cut (row r vs row 10-r), same column
    pairs = [(r, 10-r) for r in range(5)]  # (0,10),(1,9),(2,8),(3,7),(4,6)
    pair_labels = [f'row{r}↔row{10-r}' for r,_ in pairs]

    print(f'=== 2GPU Spatial Asymmetry D(r,c={col},t) = n(r,{col},t) - n({NY-1}-r,{col},t) ===')
    print(f'  11×11 grid, center=(5,5), 2GPU split at row5/6 boundary')
    print(f'  D≠0 → Trotter-ordering + split-domain asymmetry')
    print()
    print(f'  {"Step":>4}  {"C_nl":>9}', end='')
    for r,_ in pairs:
        print(f'  D(row{r}↔{10-r})', end='')
    print('  |  note')
    print('  ' + '-'*80)

    for step in sorted(p2):
        vals = p2[step]
        if len(vals) < 121: continue
        cnl = c2.get(step, float('nan'))

        ds = []
        for r, rm in pairs:
            nr  = vals[site_pos(r, col)]
            nrm = vals[site_pos(rm, col)]
            ds.append(nr - nrm)

        # Detect anomaly: wrong C(t) sign
        expected_sign = -1 if step % 2 == 1 else 1
        cnl_sign = 1 if cnl >= 0 else -1
        note = '*** SIGN FLIP' if (not math.isnan(cnl) and cnl_sign != expected_sign) else ''

        print(f'  {step:>4}  {cnl:>+9.6f}', end='')
        for d in ds:
            print(f'  {d:>+13.7f}', end='')
        print(f'  {note}')

    # 2GPU vs 1GPU comparison
    if p1:
        print()
        print(f'=== 2GPU vs 1GPU: n(r,{col},t) - n_1gpu(r,{col},t) ===')
        print(f'  Isolates 2GPU artifact (chi/BP noise cancelled)')
        print()
        common = sorted(set(p2.keys()) & set(p1.keys()))
        print(f'  {"Step":>4}  {"Δn(row4,5)":>12}  {"Δn(row5,5)":>12}  {"Δn(row6,5)":>12}')
        print('  ' + '-'*55)
        for step in common:
            v2, v1 = p2[step], p1[step]
            if len(v2) < 121 or len(v1) < 121: continue
            d4 = v2[site_pos(4,col)] - v1[site_pos(4,col)]
            d5 = v2[site_pos(5,col)] - v1[site_pos(5,col)]
            d6 = v2[site_pos(6,col)] - v1[site_pos(6,col)]
            print(f'  {step:>4}  {d4:>+12.7f}  {d5:>+12.7f}  {d6:>+12.7f}')

    # Summary: max asymmetry by step
    print()
    print('=== Asymmetry magnitude summary (max |D| over all pairs, col=5) ===')
    max_d_by_step = {}
    for step in sorted(p2):
        vals = p2[step]
        if len(vals) < 121: continue
        max_d = max(abs(vals[site_pos(r,col)] - vals[site_pos(10-r,col)]) for r,_ in pairs)
        max_d_by_step[step] = max_d
    if max_d_by_step:
        peak_step = max(max_d_by_step, key=max_d_by_step.get)
        print(f'  Peak asymmetry: step {peak_step}, |D|={max_d_by_step[peak_step]:.6f}')
        print(f'  {"Step":>4}  {"max|D|":>12}  {"C_nl":>9}')
        for step in sorted(max_d_by_step):
            cnl = c2.get(step, float('nan'))
            print(f'  {step:>4}  {max_d_by_step[step]:>12.6f}  {cnl:>+9.6f}')

if __name__ == '__main__':
    main()
