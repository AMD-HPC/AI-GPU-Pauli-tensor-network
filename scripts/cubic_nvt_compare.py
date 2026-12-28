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

def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opts = dict(x[2:].split("=") for x in sys.argv[1:] if x.startswith("--"))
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
