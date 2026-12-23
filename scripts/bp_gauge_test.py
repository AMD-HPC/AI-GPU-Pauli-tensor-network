#!/usr/bin/env python3
"""Two BPs and the BP gauge, on saved site tensors of a rectangular lattice (CF, 23 Dec 2026).

The chi x chi BP passes full matrix messages on the double layer; the chi BP keeps only their
diagonal (the diagonal approximation of arXiv:2612.27778). A change of basis X on a bond,
A_u -> A_u X and A_v -> X^-1 A_v, leaves the state, its exact contraction and the chi x chi BP
unchanged, but not the chi BP. At the chi x chi fixed point both messages of a bond can be made
diagonal at once (the BP or Vidal gauge):

    m_v = P^T P, m_u = Q Q^T, P Q = U L V^T,  X = P^-1 U L^1/2  ->  both messages become L

and there the chi BP must give the chi x chi answer.  This script checks it:

  1. chi BP and chi x chi BP on the stored tensors (compared with the program's PAULI_NLOC lines);
  2. bring the tensors to the BP gauge with the chi x chi fixed point;
  3. chi BP on the gauged tensors, started from identity messages: does it give the chi x chi map?
  4. per bond, how far the stored gauge is from the BP gauge: the off-diagonal share of the
     chi x chi messages in the stored gauge, and the spectrum L.

Usage (repo root):
  python3 scripts/bp_gauge_test.py --dump logs/cf_local/dump11x11_chi4 --steps 10,20,30 \
      [--keep LOG] [--full LOG] [--ref bmps_maps.txt --D 128]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_strip_nvt import load, program_maps  # noqa: E402

OPP = {0: 1, 1: 0, 2: 3, 3: 2}                 # l<->r, u<->d
LET = "lrud"


def neighbours(nx, ny):
    """nb[v][d] = neighbour of v across leg d (0 l, 1 r, 2 u, 3 d), or None"""
    nb = {}
    for v in range(nx * ny):
        c, k = v % nx, v // nx
        nb[v] = {0: v - 1 if c > 0 else None, 1: v + 1 if c < nx - 1 else None,
                 2: v - nx if k > 0 else None, 3: v + nx if k < ny - 1 else None}
    return nb


def env_contract(a, msgs, skip=None, p_only=None):
    """sum_p a[l,r,u,d,p] a[l',r',u',d',p] prod_{d != skip} m_d[x,x']; returns the matrix on the
    skipped leg, or a scalar when skip is None. p_only=0: identity component only."""
    t = a if p_only is None else a[..., p_only:p_only + 1]
    ket, bra = "lrud", "LRUD"
    ops, subs = [t, t], [ket + "p", bra + "p"]
    for d in range(4):
        if d != skip:
            ops.append(msgs[d]); subs.append(ket[d] + bra[d])
    out = "" if skip is None else ket[skip] + bra[skip]
    r = np.einsum(",".join(subs) + "->" + out, *ops, optimize=True)
    return float(r) if skip is None else r


def incoming(v, msg, psi, nb):
    out = {}
    for d in range(4):
        out[d] = msg[(v, d)] if nb[v][d] is not None else np.ones((1, 1))
    return out


def run_bp(psi, nx, ny, diag, init=None, tol=1e-12, maxit=2000, damp=0.0):
    """msg[(v,d)] = message arriving at v on leg d (the environment of the neighbour's side)."""
    nb = neighbours(nx, ny)
    msg = {}
    for v in range(nx * ny):
        for d in range(4):
            if nb[v][d] is not None:
                n = psi[v].shape[d]
                msg[(v, d)] = init[(v, d)].copy() if init is not None else np.eye(n)
    for it in range(maxit):
        new, err = {}, 0.0
        for (v, d) in msg:
            u = nb[v][d]
            m = env_contract(psi[u], incoming(u, msg, psi, nb), skip=OPP[d])
            if diag:
                m = np.diag(np.diag(m))
            m = 0.5 * (m + m.T)
            m = m / np.trace(m)
            if damp:
                m = (1 - damp) * m + damp * msg[(v, d)]
            err = max(err, np.abs(m - msg[(v, d)]).max())
            new[(v, d)] = m
        msg = new
        if err < tol:
            break
    return msg, it + 1, err


def nmap(psi, nx, ny, msg):
    nb = neighbours(nx, ny)
    n = np.zeros(nx * ny)
    for v in range(nx * ny):
        inc = incoming(v, msg, psi, nb)
        Z = env_contract(psi[v], inc)
        ZI = env_contract(psi[v], inc, p_only=0)
        n[v] = 1.0 - ZI / Z
    return n


def carry(prev, psi, nx, ny):
    """messages of the previous step as the start of this one, as the program does (NV_KEEP):
    padded with zeros where a bond has grown, cut where it has shrunk."""
    nb = neighbours(nx, ny)
    init = {}
    for v in range(nx * ny):
        for d in range(4):
            if nb[v][d] is None:
                continue
            n = psi[v].shape[d]
            m = np.zeros((n, n))
            if prev is not None and (v, d) in prev:
                o = prev[(v, d)]; k = min(n, o.shape[0])
                m[:k, :k] = o[:k, :k]
            if np.trace(m) <= 0:
                m = np.eye(n)
            init[(v, d)] = m / np.trace(m)
    return init


def psd_sqrt(m, eps):
    w, V = np.linalg.eigh(0.5 * (m + m.T))
    w = np.clip(w, eps * max(w.max(), 1e-300), None)
    return (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T


def bp_gauge(psi, nx, ny, msg, eps=1e-12):
    """apply X on every bond (v -> v+1 as leg r of v, v -> v+nx as leg d of v)."""
    nb = neighbours(nx, ny)
    g = {v: psi[v].copy() for v in psi}
    spec = {}
    for v in range(nx * ny):
        for d in (1, 3):
            u = nb[v][d]
            if u is None or psi[v].shape[d] == 1:
                continue
            mv = msg[(u, OPP[d])]     # arriving at u: the environment of v's side, on the bond index
            mu = msg[(v, d)]          # arriving at v: the environment of u's side
            P, Pinv = psd_sqrt(mv, eps)
            Q, _ = psd_sqrt(mu, eps)
            U, L, Vt = np.linalg.svd(P @ Q)
            X = Pinv @ U * np.sqrt(L)                 # P^-1 U L^1/2
            Xinv = (U.T @ P) / np.sqrt(L)[:, None]    # L^-1/2 U^T P
            # v gets X on leg d (A_v -> A_v X), u gets X^-1 on its opposite leg
            g[v] = np.moveaxis(np.tensordot(g[v], X, axes=([d], [0])), -1, d)
            g[u] = np.moveaxis(np.tensordot(g[u], Xinv, axes=([OPP[d]], [1])), -1, OPP[d])
            spec[(v, d)] = L / L.sum()
    return g, spec


def offdiag_share(m):
    return np.linalg.norm(m - np.diag(np.diag(m))) / np.linalg.norm(m)


def ref_maps(path, D):
    out = {}
    for line in open(path):
        q = line.split()
        if q and q[0] == "BMPS" and int(q[3]) == D and q[4] == "R":
            out[int(q[1])] = np.array(q[5:], float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--steps", default="10,20,30")
    ap.add_argument("--keep"); ap.add_argument("--full")
    ap.add_argument("--ref"); ap.add_argument("--D", type=int, default=128)
    a = ap.parse_args()
    keep = program_maps(a.keep) if a.keep else {}
    full = program_maps(a.full) if a.full else {}
    ref = ref_maps(a.ref, a.D) if a.ref else {}
    want = [int(x) for x in a.steps.split(",")]
    mC = mF = None
    for t in range(1, max(want) + 1):
        nx, ny, psi = load(a.dump, t, "cpu")
        psi = {v: x.numpy() for v, x in psi.items()}
        mC, itC, eC = run_bp(psi, nx, ny, diag=True, init=carry(mC, psi, nx, ny))
        mF, itF, eF = run_bp(psi, nx, ny, diag=False, init=carry(mF, psi, nx, ny))
        if t not in want:
            continue
        nC, nF = nmap(psi, nx, ny, mC), nmap(psi, nx, ny, mF)
        g, spec = bp_gauge(psi, nx, ny, mF)
        nb = neighbours(nx, ny); initG = carry(None, g, nx, ny)
        for (v, d), L in spec.items():
            initG[(v, d)] = np.diag(L); initG[(nb[v][d], OPP[d])] = np.diag(L)
        mG, itG, eG = run_bp(g, nx, ny, diag=True, init=initG)       # from the gauged fixed point
        mI, itI, eI = run_bp(g, nx, ny, diag=True)                   # from identity
        nI = nmap(g, nx, ny, mI)
        nG = nmap(g, nx, ny, mG)
        mGF, _, _ = run_bp(g, nx, ny, diag=False, init=initG)
        nGF = nmap(g, nx, ny, mGF)
        # gauged chi x chi messages: are they diagonal?
        offG = max(offdiag_share(m) for m in mGF.values() if m.shape[0] > 1)
        offS = [offdiag_share(m) for m in mF.values() if m.shape[0] > 1]
        print(f"=== step {t}  ({nx}x{ny}, max chi {max(max(x.shape[:4]) for x in psi.values())})")
        print(f"  iterations: chi BP {itC} ({eC:.1e})  chixchi BP {itF} ({eF:.1e})  chi BP gauged {itG} ({eG:.1e}), from identity {itI} ({eI:.1e})")
        print(f"  mean n: chi {nC.mean():.6f}  chixchi {nF.mean():.6f}  chi gauged {nG.mean():.6f}  chixchi gauged {nGF.mean():.6f}")
        if keep.get(t) is not None:
            print(f"  |chi BP - program (keep log)|max  {np.abs(nC - keep[t]).max():.2e}")
        if full.get(t) is not None:
            print(f"  |chixchi BP - program (full log)|max {np.abs(nF - full[t]).max():.2e}   (full log: own tensors)")
        print(f"  |chixchi gauged - chixchi|max {np.abs(nGF - nF).max():.2e}   (gauge invariance of chi x chi)")
        print(f"  |chi gauged - chixchi|max     {np.abs(nG - nF).max():.2e}   (the claim)")
        print(f"  |chi gauged, from identity - chixchi|max {np.abs(nI - nF).max():.2e}")
        print(f"  |chi stored - chixchi|max     {np.abs(nC - nF).max():.2e}")
        print(f"  off-diagonal share of chixchi messages: stored gauge median {np.median(offS):.3f} max {max(offS):.3f};"
              f" BP gauge max {offG:.1e}")
        if ref.get(t) is not None:
            r = np.clip(ref[t], 0, None)
            for name, n in (("chi stored", nC), ("chixchi", nF), ("chi gauged", nG)):
                S, Sr = n.sum(), r.sum()
                print(f"  vs reference D={a.D}: {name:11s} dS/S {S / Sr - 1:+.4f}  max|dn| {np.abs(n - r).max():.4f}")


if __name__ == "__main__":
    main()
