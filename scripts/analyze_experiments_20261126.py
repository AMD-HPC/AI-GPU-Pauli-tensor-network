#!/usr/bin/env python3
"""
analyze_experiments_20261126.py — Analyze 2026-11-26 experiment results.

Experiments:
  Exp 0: Validation 1GPU vs 2GPU, chi=60, 3 steps  (logs/exp0_validation/)
  Exp 1: Chi scaling 11x11, 5 steps               (logs/exp1_chi_scaling/)
  Exp 2: 40-cycle wavefront chi=60                 (logs/exp2_wavefront/)
  Exp 3: Seismic bond detection 11x11              (logs/exp3_seismic/)
  Exp 4: 7x14 new grid                             (logs/exp4_7x14/)
  Exp 6: BP iteration sensitivity                  (logs/exp6_bp_sens/)
"""
import os, sys, re, math

LOG_ROOT = '/scratch/MPF/CppSim/logs'

def parse_steps(path):
    """Return dict step → {chi, t, C_nl} and list of PAULI_NL arrays."""
    steps, pauli = {}, {}
    if not os.path.exists(path): return steps, pauli
    with open(path) as f:
        for line in f:
            # Works for both 1GPU ("STEP N  C_nl V  C_n1 V  C_n2 V  C_n3 V  chi C  ...  t T")
            # and 2GPU         ("STEP N  chi C  bp0 N/V  bp1 N/V  t T")
            m = re.match(r'STEP (\d+)\b', line)
            if m:
                s = int(m.group(1))
                chi_m = re.search(r'\bchi (\d+)\b', line)
                t_m   = re.search(r'\bt ([\d.]+)\s*$', line)
                cnl_m = re.search(r'C_nl ([+-][\d.]+)', line)
                if chi_m and t_m:
                    steps[s] = {
                        'chi':  int(chi_m.group(1)),
                        't':    float(t_m.group(1)),
                        'C_nl': float(cnl_m.group(1)) if cnl_m else None,
                    }
            if line.startswith('PAULI_NL '):
                parts = line.split()
                pauli[int(parts[1])] = list(map(float, parts[2:]))
    return steps, pauli

def max_rel_err(r, g, thr=1e-4):
    n = min(len(r), len(g))
    return max((abs(r[i]-g[i])/r[i] for i in range(n) if r[i] > thr), default=0.0)

# ─────────────────────────────────────────────────────────────────────────────
print('=' * 70)
print('EXP 0: Validation 1GPU vs 2GPU  (chi=60, 3 steps, center=61)')
print('=' * 70)
r1, p1 = parse_steps(f'{LOG_ROOT}/exp0_validation/1gpu_chi60_s3.log')
r2, p2 = parse_steps(f'{LOG_ROOT}/exp0_validation/2gpu_chi60_s3.log')
if r1 and r2:
    print(f'{"Step":>5}  {"chi":>5}  {"1GPU_t":>8}  {"2GPU_t":>8}  '
          f'{"speedup":>8}  {"ctr_rel%":>9}  {"max_rel%":>9}')
    for s in sorted(r1):
        if s not in r2: continue
        t1, t2 = r1[s]['t'], r2[s]['t']
        mr = max_rel_err(p1.get(s,[]), p2.get(s,[]))
        cr = abs(p1[s][60]-p2[s][60])/p1[s][60]*100 if s in p1 and s in p2 else 0
        print(f'  {s:>3}  {r1[s]["chi"]:>5}  {t1:>8.2f}s  {t2:>8.2f}s  '
              f'  {t1/t2:>6.2f}×  {cr:>8.2f}%  {100*mr:>8.2f}%')
else:
    print('  [data not ready]')

# ─────────────────────────────────────────────────────────────────────────────
print()
print('=' * 70)
print('EXP 1: Chi scaling 11×11  (5 steps, center=61)')
print('=' * 70)
print(f'{"chi":>5}  {"mode":>6}  {"step":>5}  {"chi_act":>8}  {"t_step":>8}  {"sum_nv":>10}')
for chi in [20, 40, 60, 70]:
    for mode, path in [('1GPU', f'{LOG_ROOT}/exp1_chi_scaling/1gpu_chi{chi}_s5.log'),
                       ('2GPU', f'{LOG_ROOT}/exp1_chi_scaling/2gpu_chi{chi}_s5.log')]:
        s, p = parse_steps(path)
        if not s:
            print(f'  {chi:>3}  {mode:>6}  --  [not ready]')
            continue
        last = max(s.keys())
        nv_sum = sum(p.get(last,[])) if last in p else 0
        print(f'  {chi:>3}  {mode:>6}  {last:>5}  {s[last]["chi"]:>8}  {s[last]["t"]:>8.2f}s  {nv_sum:>10.6f}')

# ─────────────────────────────────────────────────────────────────────────────
print()
print('=' * 70)
print('EXP 2: 40-cycle wavefront  (chi=60, 2GPU, center=61)')
print('=' * 70)
s2, p2 = parse_steps(f'{LOG_ROOT}/exp2_wavefront/2gpu_chi60_s40.log')
if s2:
    last2 = max(s2.keys())
    print(f'  Completed steps: {last2}/40')
    print(f'  {"Step":>5}  {"chi":>5}  {"t_step":>8}  {"sum_n(v,t)":>12}')
    for s in sorted(s2.keys()):
        nv = sum(p2.get(s,[]))
        print(f'  {s:>5}  {s2[s]["chi"]:>5}  {s2[s]["t"]:>8.2f}s  {nv:>12.6f}')
else:
    print('  [not ready]')

# ─────────────────────────────────────────────────────────────────────────────
print()
print('=' * 70)
print('EXP 3: Seismic bond detection  (bond 170, centers=13,97,101,27)')
print('=' * 70)
sb, pb = parse_steps(f'{LOG_ROOT}/exp3_seismic/1gpu_base.log')
sp, pp = parse_steps(f'{LOG_ROOT}/exp3_seismic/2gpu_pert_b170.log')
if sb and sp:
    NX = 11
    centers = [12, 96, 100, 26]  # 0-based
    print(f'  {"center":>8}  {"step":>5}  {"n_base":>10}  {"n_pert":>10}  {"dlogT":>10}')
    last = max(sb.keys())
    for c in centers:
        nb = pb.get(last, [])[c] if last in pb else 0
        np_ = pp.get(last, [])[c] if last in pp else 0
        dlt = math.log(np_/nb) if nb>0 and np_>0 else float('nan')
        print(f'  {c+1:>8}  {last:>5}  {nb:>10.6f}  {np_:>10.6f}  {dlt:>10.4f}')
else:
    print('  [not ready]')

# ─────────────────────────────────────────────────────────────────────────────
print()
print('=' * 70)
print('EXP 4: 7×14 new grid  (2GPU, chi=60, 5 steps)')
print('=' * 70)
s4, p4 = parse_steps(f'{LOG_ROOT}/exp4_7x14/2gpu_chi60_s5.log')
if s4:
    last4 = max(s4.keys())
    print(f'  Steps done: {last4}  chi_actual={s4[last4]["chi"]}  t_last={s4[last4]["t"]:.2f}s')
    print(f'  sum_n(v,t) at step {last4}: {sum(p4.get(last4,[])):.6f}')
else:
    print('  [not ready]')

# ─────────────────────────────────────────────────────────────────────────────
print()
print('=' * 70)
print('EXP 6: BP iteration sensitivity  (chi=60, 5 steps, center=61)')
print('=' * 70)
ref6s, ref6p = parse_steps(f'{LOG_ROOT}/exp0_validation/2gpu_chi60_s3.log')  # reference
print(f'  {"bp_il":>7}  {"step":>5}  {"t_step":>8}  {"ctr_rel%":>10}  {"max_rel%":>10}')
for bpil in [1, 5, 20]:
    path = f'{LOG_ROOT}/exp6_bp_sens/2gpu_bpil{bpil}.log'
    si, pi = parse_steps(path)
    if not si:
        print(f'  {bpil:>7}  --  [not ready]')
        continue
    for s in sorted(si):
        if s not in ref6p: continue
        mr = max_rel_err(ref6p[s], pi.get(s,[]))
        cr = abs(ref6p[s][60]-pi[s][60])/ref6p[s][60]*100 if s in pi else 0
        print(f'  {bpil:>7}  {s:>5}  {si[s]["t"]:>8.2f}s  {cr:>9.2f}%  {100*mr:>9.2f}%')

print()
print('Done.')
