#!/usr/bin/env python3
"""compare.py A.log B.log : C(t) and n_loc of two runs, plus the self-checks of A.
C(t) is read from C_NL lines, or from the STEP line of the one-card program."""
import sys, math
def rd(f):
    C, N, it = {}, {}, {}
    for l in open(f):
        q = l.split()
        if l.startswith("C_NL "): C[int(q[1])] = float(q[2])
        elif l.startswith("STEP ") and "C_nl" in l: C[int(q[1])] = float(q[3])
        elif l.startswith("PAULI_NLOC "): N[int(q[1])] = [float(x) for x in q[2:]]
        elif l.startswith("[ct_bp]"): it[len(it) + 1] = int(q[1].split("=")[1])
    return C, N, it
a, b = rd(sys.argv[1]), rd(sys.argv[2])
steps = sorted(set(a[0]) & set(b[0]))
if not steps: sys.exit(f"{sys.argv[1]}: no common steps ({len(a[0])} vs {len(b[0])})")
dc = max(abs(a[0][s] - b[0][s]) for s in steps)
rel = max(abs(a[0][s] - b[0][s]) / abs(b[0][s]) for s in steps)
sign_bad = [s for s in a[0] if (-1) ** s * a[0][s] <= 0]
ns = sorted(set(a[1]) & set(b[1]))
same_len = all(len(a[1][s]) == len(b[1][s]) for s in ns)
dn = max((abs(x - y) for s in ns for x, y in zip(a[1][s], b[1][s])), default=float("nan"))
ctr = max(range(len(a[1][ns[-1]])), key=lambda i: a[1][1][i]) if ns else -1
bound_bad = [s for s in ns if s in a[0] and a[1][s][ctr] < a[0][s] ** 2 - 1e-6]
sum_bad = [s for s in ns if sum(a[1][s]) < 1 - 1e-4]
print(f"{sys.argv[1].split('/')[-1]:34s} vs {sys.argv[2].split('/')[-1]:26s} steps {len(steps)}: max|dC| {dc:.1e} ({100*rel:.2f}%)  "
      f"max|dn_loc| {dn:.1e} (sites {len(a[1][ns[0]]) if ns else 0}{'' if same_len else ' LENGTH MISMATCH'})  "
      f"sign {'ok' if not sign_bad else sign_bad}  n(centre)>=C^2 {'ok' if not bound_bad else bound_bad}  "
      f"sum n>=1 {'ok' if not sum_bad else sum_bad}  ct_bp iters max {max(a[2].values()) if a[2] else '-'}")
