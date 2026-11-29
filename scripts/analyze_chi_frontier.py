#!/usr/bin/env python3
"""Chi dependence of the wave: front arrival step and n_loc by amplitude band, vs a reference chi.

Reads PAULI_NLOC from three 2GPU logs (paths below). Run from the repo root:
  python3 -I scripts/analyze_chi_frontier.py
"""
import math,statistics as st
def load(p):
    N={}
    for l in open(p):
        if l.startswith("PAULI_NLOC "):
            q=l.split(); N[int(q[1])]=[float(x) for x in q[2:]]
    return N
R={10:load("logs/repro_fixed/2gpu_chi10_s40.log"),20:load("logs/repro_fixed/2gpu_chi20_s40.log"),40:load("logs/long40/2gpu_chi40_s40.log")}
T=range(1,41)
print("A. Arrival step = first step with n_loc >= thr, per site (121 sites), vs chi=40")
for thr in (1e-1,1e-2,1e-3,1e-4):
    arr={}
    for chi in R:
        arr[chi]=[next((t for t in T if R[chi][t][i]>=thr),None) for i in range(121)]
    for chi in (10,20):
        diffs=[(arr[chi][i] or 99)-(arr[40][i] or 99) for i in range(121)]
        same=sum(1 for d in diffs if d==0)
        never=sum(1 for i in range(121) if arr[chi][i] is None and arr[40][i] is not None)
        late=[d for d in diffs if 0<d<50]
        early=[d for d in diffs if d<0]
        print(f"  thr={thr:.0e} chi={chi}: same step at {same:3d}/121 sites; later at {len(late):3d} (max +{max(late) if late else 0} steps); earlier at {len(early):3d}; never reaches thr at {never} sites")
print()
print("B. Signed ln(n_chi / n_40) by amplitude band of n_loc(chi=40), pooled over steps 2-12 (median, and 10th-90th percentile)")
bands=[(1e-1,1.01),(1e-2,1e-1),(1e-3,1e-2),(1e-4,1e-3),(1e-6,1e-4)]
for lo,hi in bands:
    row=f"  n_40 in [{lo:.0e},{hi:.0e}):"
    for chi in (10,20):
        v=[math.log(R[chi][t][i]/R[40][t][i]) for t in range(2,13) for i in range(121) if lo<=R[40][t][i]<hi and R[chi][t][i]>0]
        v.sort()
        row+=f"   chi={chi}: n={len(v):4d} median {st.median(v):+.3f}  [{v[len(v)//10]:+.3f}, {v[9*len(v)//10]:+.3f}]"
    print(row)
