#!/usr/bin/env python3
"""Pauli weight n(v,t) of the stored state on a rectangular lattice, from saved site tensors, by a
boundary-MPS contraction of the DOUBLE LAYER (controlled, not exact): the reference proposed in
NOTES_20261213_cf_reply.md §4 for the lattices where an exact contraction does not fit.

The double layer is merged site by site into T_v[l,r,u,d] = sum_p psi[l,r,u,d,p] psi[l',r',u',d',p]
(bond dimension chi_b^2), and T_v^I with p = I only. Boundary MPSs are brought from the top and from
the bottom by zip-up (SVD truncation to a boundary dimension Dbd while each row is absorbed); every
row is then contracted exactly between its two boundaries, and

    n(v) = 1 - <T^I at v> / <T at v>      (same environment for both: its scale cancels)

The result converges to the exact value as Dbd grows. Checks: --D list (convergence in Dbd),
--transpose (contract by columns instead of rows), --exact (compare with EXACT lines of
exact_strip_nvt.py).

Usage (repo root):
  python3 scripts/boundary_mps_nvt.py --dump DIR --log LOG --steps 10,20,30 --D 16,32,64
      [--transpose] [--exact maps.txt] [--out maps.txt] [--threads N]
Tensors: NV_DUMP_DIR=dir NV_DUMP_STEPS=a-b ./main_split_rect{NY}x{NX}_k1 ...  (one strip).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_strip_nvt import load, program_maps  # noqa: E402  (same tensor format)


def double_layer(psi, identity_only=False):
    """psi[l,r,u,d,p] -> T[(l l'), (r r'), (u u'), (d d')]"""
    t = psi[..., 0:1] if identity_only else psi
    T = torch.einsum("abcdp,efghp->aebfcgdh", t, psi[..., 0:1] if identity_only else psi)
    s = psi.shape
    return T.reshape(s[0] ** 2, s[1] ** 2, s[2] ** 2, s[3] ** 2).contiguous()


def grid_from(psi, nx, ny, transpose):
    """grid[k][c] = (T, T_I) with legs (l, r, u, d); transposed lattice if asked."""
    G = [[None] * nx for _ in range(ny)]
    for k in range(ny):
        for c in range(nx):
            v = k * nx + c
            G[k][c] = (double_layer(psi[v]), double_layer(psi[v], True))
    if not transpose:
        return G, [[k * nx + c for c in range(nx)] for k in range(ny)]
    # columns become rows: (l, r, u, d) -> (u, d, l, r)
    Gt = [[tuple(x.permute(2, 3, 0, 1).contiguous() for x in G[k][c]) for k in range(ny)] for c in range(nx)]
    return Gt, [[k * nx + c for k in range(ny)] for c in range(nx)]


def flip_rows(G):
    """upside down: row order reversed, u <-> d"""
    return [[tuple(x.permute(0, 1, 3, 2).contiguous() for x in site) for site in row] for row in reversed(G)]


def zipup(B, row, Dbd):
    """absorb one row (MPO T[l,r,u,d], u contracted with the MPS leg) into boundary MPS B[a,u,b];
    returns the new MPS B'[a,d,b] truncated to Dbd, and the discarded weight (largest relative)."""
    n = len(B)
    # right-canonical B first, so that the zip-up truncation is near-optimal
    B = [b.clone() for b in B]
    for c in range(n - 1, 0, -1):
        a, u, b = B[c].shape
        q, r = torch.linalg.qr(B[c].reshape(a, u * b).T)   # B = r^T q^T
        B[c] = q.T.reshape(-1, u, b)
        B[c - 1] = torch.einsum("xuy,zy->xuz", B[c - 1], r)
    logs = float(torch.log(B[0].norm()))
    B[0] = B[0] / B[0].norm()
    out, disc = [], 0.0
    C = torch.ones(1, 1, 1, dtype=B[0].dtype, device=B[0].device)          # C[alpha, a, l]
    for c in range(n):
        T = row[c][0]
        X = torch.einsum("xal,auy,lrud->xdyr", C, B[c], T)                 # [alpha, d, b, r]
        al, d, b, r = X.shape
        if c == n - 1:
            out.append(X.reshape(al, d, b * r))                              # b = r = 1 at the edge
            break
        M = X.reshape(al * d, b * r)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        k = min(Dbd, int((S > S[0] * 1e-15).sum()))
        if k < S.numel():
            disc = max(disc, float((S[k:] ** 2).sum() / (S ** 2).sum()))
        out.append(U[:, :k].reshape(al, d, k))
        C = (S[:k, None] * Vh[:k]).reshape(k, b, r)
        logs += float(torch.log(C.norm())); C = C / C.norm()
    logs += float(torch.log(out[-1].norm())); out[-1] = out[-1] / out[-1].norm()
    return out, disc, logs


def boundaries(G, Dbd):
    """env[k] = boundary MPS of rows 0..k-1, open legs = the u legs of row k"""
    nx = len(G[0])
    env = [[torch.ones(1, G[0][c][0].shape[2], 1, dtype=torch.float64) for c in range(nx)]]
    disc, logs = 0.0, [0.0]
    for k in range(len(G) - 1):
        B, d, l = zipup(env[-1], G[k], Dbd)
        env.append(B); disc = max(disc, d); logs.append(logs[-1] + l)
    return env, disc, logs


def row_values(top, row, bot):
    """for each site of the row: (<T>, <T_I>) with every other site full, exact within the row"""
    n = len(row)

    def step(L, c, which):
        return torch.einsum("alb,aux,lrud,bdy->xry", L, top[c], row[c][which], bot[c])

    one = torch.ones(1, 1, 1, dtype=torch.float64)
    Ls, lz = [one], 0.0
    for c in range(n):
        L = step(Ls[-1], c, 0); lz += float(torch.log(L.norm())); Ls.append(L / L.norm())
    full = float(Ls[-1].sum())
    Rs = [one]
    for c in reversed(range(n)):
        R = torch.einsum("xry,aux,lrud,bdy->alb", Rs[0], top[c], row[c][0], bot[c])
        Rs.insert(0, R / R.norm())
    vals = []
    for c in range(n):
        z = float((step(Ls[c], c, 0) * Rs[c + 1]).sum())
        zi = float((step(Ls[c], c, 1) * Rs[c + 1]).sum())
        vals.append(1.0 - zi / z)
    return vals, lz + float(np.log(abs(full))) if full != 0 else float("nan"), full


def nvt(psi, nx, ny, Dbd, transpose=False):
    G, sites = grid_from(psi, nx, ny, transpose)
    top, d1, lt = boundaries(G, Dbd)
    botf, d2, lb = boundaries(flip_rows(G), Dbd)
    R = len(G)
    # bottom environment of row k: flipped env of flipped row R-1-k, legs already facing up = d of row k
    n = np.zeros(nx * ny)
    lnZ = []   # ln of the double-layer sum, estimated through each row (same value if converged)
    for k in range(R):
        vals, lz, full = row_values(top[k], G[k], botf[R - 1 - k])
        lnZ.append(lz + lt[k] + lb[R - 1 - k] if full > 0 else float("nan"))
        for c, v in enumerate(vals):
            n[sites[k][c]] = v
    return n, max(d1, d2), lnZ


def exact_maps(path):
    out = {}
    for line in open(path):
        q = line.split()
        if q and q[0] == "EXACT":
            out[int(q[1])] = np.array(q[2:], float)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True); ap.add_argument("--log", default=None)
    ap.add_argument("--steps", required=True, help="comma list or a-b")
    ap.add_argument("--D", default="16,32,64", help="boundary dimensions, comma list")
    ap.add_argument("--transpose", action="store_true")
    ap.add_argument("--exact", default=None, help="EXACT maps file to compare with")
    ap.add_argument("--compare", default=None, help="second log (e.g. the chi x chi BP) to compare with")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if "-" in a.steps:
        s0, s1 = (int(x) for x in a.steps.split("-")); steps = list(range(s0, s1 + 1))
    else:
        steps = [int(x) for x in a.steps.split(",")]
    Ds = [int(x) for x in a.D.split(",")]
    prog = program_maps(a.log) if a.log else {}
    comp = program_maps(a.compare) if a.compare else {}
    ex = exact_maps(a.exact) if a.exact else {}
    fout = open(a.out, "a") if a.out else None
    print("# boundary MPS of the double layer, " + ("columns" if a.transpose else "rows")
          + "; mean abs / largest site difference against: the log (A), --compare (B), --exact (E), the previous D (dD)")
    for t in steps:
        nx, ny, psi = load(a.dump, t, "cpu")
        prev = None
        for D in Ds:
            t0 = time.time()
            n, disc, lnZ = nvt(psi, nx, ny, D, a.transpose)
            z = np.array(lnZ)
            line = (f"step {t:3d}  D {D:4d}  mean {n.mean():.5f}  disc {disc:.1e}"
                    f"  lnZ {np.nanmedian(z):+.4f} (rows {np.nanmin(z):+.3f}..{np.nanmax(z):+.3f})")
            for tag, ref in (("A", prog.get(t)), ("B", comp.get(t)), ("E", ex.get(t)), ("dD", prev)):
                if ref is not None:
                    line += f"  {tag} {abs(n - ref).mean():.5f}/{abs(n - ref).max():.4f}"
            line += f"  min {n.min():+.1e} max {n.max():.4f}  {time.time() - t0:.0f}s"
            print(line, flush=True)
            if fout:
                fout.write(f"BMPS {t} D {D} {'T' if a.transpose else 'R'} " + " ".join(f"{x:.7e}" for x in n) + "\n")
                fout.flush()
            prev = n


if __name__ == "__main__":
    main()
