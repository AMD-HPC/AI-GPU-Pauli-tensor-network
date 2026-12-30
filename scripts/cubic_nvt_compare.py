#!/usr/bin/env python3
"""
cubic_nvt_compare.py — compare n(v,t) (PAULI_NLOC) between two cubic-lattice runs
of the same (NX,NY) cross-section but different z-height, to see the z-boundary
wave deformation (the "bounce").

The two runs share the sub-lattice z=0..min(NZ)-1; before the reflected wave from
a z-face returns, the maps must be identical site-by-site. The first site where
they differ, and when, is the reflection.

Usage:
    python3 -I scripts/cubic_nvt_compare.py LOG_A NX_A NY_A  LOG_B NX_B NY_B [--center=S0]

Site indexing (0-based): s = z*NX*NY + y*NX + x  (x fastest).
PAULI_NLOC line: "PAULI_NLOC <step> n0 n1 ... n_{Nsite-1}".
"""
import sys

def parse(path, nx, ny):
    """Return {step: [n per site]} and NZ inferred from field count."""
    steps = {}
    nz = None
    with open(path) as f:
        for line in f:
            if not line.startswith("PAULI_NLOC"):
                continue
            p = line.split()
            t = int(p[1])
            vals = [float(x) for x in p[2:]]
            steps[t] = vals
            if nz is None:
                n = len(vals)
                assert n % (nx*ny) == 0, f"{n} sites not divisible by {nx*ny}"
                nz = n // (nx*ny)
    return steps, nz

def coord(s, nx, ny):
    x = s % nx
    y = (s // nx) % ny
    z = s // (nx*ny)
    return x, y, z

def cdf_distances(nA, nB, nx, ny, nz_lo):
    """CDF-family distances (distances paper, Eqs. 1-4) between two n(v,t) maps,
    over the shared box z=0..nz_lo-1. 2D CDF (Eq.2) generalised to the 3D orthant
    CDF F(i,j,k); level CDF (Eq.3) on L=x+y+z (paper Sec.7: "levels i+j+t").
    Returns S_A, S_B (total shared weight, compared separately) and the shape
    distances d_KS (3D orthant), d_KSL (level), d_tv (Eq.4a), d_H (Eq.4b)."""
    def grid_and_sum(n):
        g = [[[n[z*nx*ny + y*nx + x] for x in range(nx)] for y in range(ny)]
             for z in range(nz_lo)]
        S = sum(n[z*nx*ny + y*nx + x]
                for z in range(nz_lo) for y in range(ny) for x in range(nx))
        return g, S
    gA, SA = grid_and_sum(nA)
    gB, SB = grid_and_sum(nB)
    if SA <= 0 or SB <= 0:
        return dict(SA=SA, SB=SB, dKS=0.0, dKSL=0.0, dtv=0.0, dH=0.0)
    # shape p = n / S  (Eq.1)
    pA = [[[gA[z][y][x]/SA for x in range(nx)] for y in range(ny)] for z in range(nz_lo)]
    pB = [[[gB[z][y][x]/SB for x in range(nx)] for y in range(ny)] for z in range(nz_lo)]
    # 3D orthant CDF via incremental prefix sum; d_KS = max|F_A - F_B| (Eq.2 KS)
    def orthant(p):
        F = [[[0.0]*nx for _ in range(ny)] for _ in range(nz_lo)]
        for z in range(nz_lo):
            for y in range(ny):
                for x in range(nx):
                    v = p[z][y][x]
                    if x: v += F[z][y][x-1]
                    if y: v += F[z][y-1][x]
                    if z: v += F[z-1][y][x]
                    if x and y: v -= F[z][y-1][x-1]
                    if x and z: v -= F[z-1][y][x-1]
                    if y and z: v -= F[z-1][y-1][x]
                    if x and y and z: v += F[z-1][y-1][x-1]
                    F[z][y][x] = v
        return F
    FA, FB = orthant(pA), orthant(pB)
    dKS = max(abs(FA[z][y][x]-FB[z][y][x])
              for z in range(nz_lo) for y in range(ny) for x in range(nx))
    # level CDF on L=x+y+z; d_KSL = max_L |G_A-G_B| (Eq.3)
    Lmax = (nx-1)+(ny-1)+(nz_lo-1)
    gLA = [0.0]*(Lmax+1); gLB = [0.0]*(Lmax+1)
    dtv = 0.0; bc = 0.0
    for z in range(nz_lo):
        for y in range(ny):
            for x in range(nx):
                L = x+y+z
                gLA[L] += pA[z][y][x]; gLB[L] += pB[z][y][x]
                dtv += abs(pA[z][y][x]-pB[z][y][x])
                bc  += (pA[z][y][x]*pB[z][y][x])**0.5
    cA = cB = 0.0; dKSL = 0.0
    for L in range(Lmax+1):
        cA += gLA[L]; cB += gLB[L]
        dKSL = max(dKSL, abs(cA-cB))
    dH = (max(0.0, 1.0-bc))**0.5
    return dict(SA=SA, SB=SB, dKS=dKS, dKSL=dKSL, dtv=0.5*dtv, dH=dH)

def _fit(xs, ys):
    """ordinary least squares line y=a*x+b; residual std with ddof=2."""
    n = len(xs)
    sx = sum(xs); sy = sum(ys); sxx = sum(x*x for x in xs); sxy = sum(x*y for x, y in zip(xs, ys))
    den = n*sxx - sx*sx
    a = (n*sxy - sx*sy)/den if den else 0.0
    b = (sy - a*sx)/n
    if n > 2:
        s = (sum((y-(a*x+b))**2 for x, y in zip(xs, ys))/(n-2))**0.5
    else:
        s = 0.0
    return a, b, s

def walk_forward(t, y, start, min_train, threshold, window=0):
    """One-step-ahead prediction of y=log10(d_KS) from a run's own past (Paolo's procedure,
    plot_rail_walkforward.py): fit a line to points seen so far, predict the next, score the
    residual in units of past residual spread sigma; flag score>threshold (one-sided: only an
    increase is an anomaly). Returns lists pred, sig, z, flag."""
    import math
    n = len(y)
    pred = [math.nan]*n; sig = [math.nan]*n; z = [math.nan]*n; flag = [False]*n
    train = []
    i0 = next((i for i, tt in enumerate(t) if tt >= start), n)
    for k in range(i0, n):
        tr = train[-window:] if window else train
        tr = [i for i in tr if not math.isnan(y[i])]
        if len(tr) >= min_train and not math.isnan(y[k]):
            a, b, s = _fit([float(t[i]) for i in tr], [y[i] for i in tr])
            pred[k] = a*t[k] + b; sig[k] = s
            if s > 0:
                z[k] = (y[k] - pred[k])/s
                flag[k] = z[k] > threshold
        if not math.isnan(y[k]):
            train.append(k)
    return pred, sig, z, flag

def rail_mode(log, nx, ny, start, min_train, threshold):
    """Smoothness rail of one run: step-to-step 3D CDF distance d(t->t+1), then the
    walk-forward consistency score on d_KS. Self-contained, no reference run."""
    import math
    steps_map, nz = parse(log, nx, ny)
    steps = sorted(steps_map)
    pairs = [(steps[k], steps[k+1]) for k in range(len(steps)-1)]
    rows = [(s, cdf_distances(steps_map[s], steps_map[t2], nx, ny, nz)) for (s, t2) in pairs]
    ts = [s for s, _ in rows]
    ylist = [d['dKS'] for _, d in rows]
    ylog = [math.log10(v) if v > 0 else math.nan for v in ylist]
    pred, sig, zc, flag = walk_forward(ts, ylog, start, min_train, threshold)
    print(f"# rail of {log} ({nx}x{ny}x{nz}); step t->t+1; walk-forward on log10 d_KS "
          f"(start={start}, min_train={min_train}, threshold={threshold}sigma)")
    print("# t->t+1   d_KS      d_KSL     d_tv      d_H       pred_dKS   score   flag")
    flagged = []
    for i, (s, d) in enumerate(rows):
        pr = f"{10**pred[i]:.3e}" if not math.isnan(pred[i]) else "   -   "
        zz = f"{zc[i]:+5.1f}" if not math.isnan(zc[i]) else "  -  "
        fl = "FLAG" if flag[i] else ""
        if flag[i]:
            flagged.append((s, zc[i]))
        print(f"  {s:3d}->{s+1:<3d}  {d['dKS']:.3e} {d['dKSL']:.3e} {d['dtv']:.3e} {d['dH']:.3e}  "
              f"{pr}  {zz}  {fl}")
    print("# flagged (score>%g): %s" % (threshold,
          ", ".join(f"{s}->{s+1} ({z:+.1f})" for s, z in flagged) or "none"))

def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opts = {}
    for x in sys.argv[1:]:
        if x.startswith("--"):
            kv = x[2:].split("=", 1)
            opts[kv[0]] = kv[1] if len(kv) > 1 else True
    # rail mode: one log (LOG NX NY [--rail]); comparison mode: two logs (6 positional)
    if "rail" in opts or len(a) == 3:
        rail_mode(a[0], int(a[1]), int(a[2]),
                  int(opts.get("start", "2")), int(opts.get("min_train", "3")),
                  float(opts.get("threshold", "5")))
        return
    logA, nxA, nyA, logB, nxB, nyB = a[0], int(a[1]), int(a[2]), a[3], int(a[4]), int(a[5])
    assert (nxA, nyA) == (nxB, nyB), "cross-sections must match"
    nx, ny = nxA, nyA

    A, nzA = parse(logA, nx, ny)
    B, nzB = parse(logB, nx, ny)
    nz_lo = min(nzA, nzB)
    cx, cy, cz = coord(int(opts.get("center", "31")), nx, ny)
    print(f"# A={logA} ({nx}x{ny}x{nzA})   B={logB} ({nx}x{ny}x{nzB})")
    print(f"# source (1,1,1-type) at ({cx},{cy},{cz}); shared z=0..{nz_lo-1}")
    print(f"# far z-face: A at z={nzA-1} (dist {nzA-1-cz}), B at z={nzB-1} (dist {nzB-1-cz})")

    steps = sorted(set(A) & set(B))
    # 0) CDF-family distances (distances paper, Eqs. 1-4) over the shared box
    print("\n# CDF distances over shared box (distances paper, 3D orthant F(i,j,k), level L=x+y+z)")
    print("# step   S_A       S_B       d_KS      d_KSL     d_tv      d_H")
    for t in steps:
        d = cdf_distances(A[t], B[t], nx, ny, nz_lo)
        print(f"  {t:3d}  {d['SA']:.4e} {d['SB']:.4e} {d['dKS']:.3e} {d['dKSL']:.3e} "
              f"{d['dtv']:.3e} {d['dH']:.3e}")

    # 1) per-step max |dn| over the SHARED sub-lattice, and where it occurs
    print("\n# step  max|dn_shared|   at(x,y,z)    n_A      n_B")
    for t in steps:
        best = (-1.0, None)
        for z in range(nz_lo):
            for y in range(ny):
                for x in range(nx):
                    s = z*nx*ny + y*nx + x
                    d = abs(A[t][s] - B[t][s])
                    if d > best[0]:
                        best = (d, (x, y, z, A[t][s], B[t][s]))
        d, (x, y, z, na, nb) = best
        print(f"  {t:3d}   {d:.3e}    ({x},{y},{z})   {na:.4e} {nb:.4e}")

    # 2) z-profile through the source column (x=cx, y=cy), both runs
    print("\n# z-profile through source column (x=%d,y=%d):  z : n_A | n_B" % (cx, cy))
    for t in steps:
        print(f"  step {t}:")
        for z in range(max(nzA, nzB)):
            s = z*nx*ny + cy*nx + cx
            na = f"{A[t][s]:.4e}" if z < nzA else "   -   "
            nb = f"{B[t][s]:.4e}" if z < nzB else "   -   "
            print(f"    z={z}: {na} | {nb}")

if __name__ == "__main__":
    main()
