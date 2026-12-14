#!/usr/bin/env python3
"""The slow steps of the chi x chi BP on 21x21 (CF, 13 Dec, §3): which bond carries the large
off-diagonal share, is it a nearly degenerate pair of the stored bond vector, is the share only
a matter of basis, and does a near-diagonal solution still exist?

For every step (warm chain of the chi x chi BP from the first step given):
  - the message with the largest off-diagonal share: site, direction, bond id, bond dimension;
  - the stored bond vector of that bond (L line of the dump) and its closest pair of entries;
  - a quantity that does not depend on the basis of the bond: the eigenvalues of M_ab M_ba
    (normalized to sum 1) against the stored bond vector, squared and to the fourth power,
    normalized the same way;
at the steps of --zero: the converged messages with their off-diagonal part set to zero are
iterated again (a copy), and the solution reached is compared with the one on the chain.

Usage (inside the container, repo root):
  python3 scripts/slow_steps_bond.py --dump DIR --steps 30-56 --report 40 --zero 44,48,52
"""
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0, "scripts")
import nvt_matrix_bp as B

DIRS = ("L", "R", "U", "D")


def bonds_of(dump, step):
    ends, lam = {}, {}
    for line in open(f"{dump}/tensors_{step}.txt"):
        q = line.split()
        if q[0] == "B":
            ends[(int(q[2]), int(q[3]))] = int(q[1]); ends[(int(q[3]), int(q[2]))] = int(q[1])
        elif q[0] == "L":
            lam[int(q[1])] = np.array(q[2:], float)
    return ends, lam


def norm1(x):
    x = np.sort(np.abs(x))[::-1]
    return x / x.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True); ap.add_argument("--steps", required=True)
    ap.add_argument("--report", type=int, default=40); ap.add_argument("--zero", default="")
    ap.add_argument("--tol", type=float, default=1e-8); ap.add_argument("--max-iter", type=int, default=5000)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    s0, s1 = (int(x) for x in a.steps.split("-"))
    zero = [int(x) for x in a.zero.split(",") if x]
    M = None
    for t in range(s0, s1 + 1):
        nx, ny, chi, T, nb, parity = B.load_batched(a.dump, t, a.device)
        fresh = B.identity_messages(T, nb)
        if M is None:
            M = fresh
        else:
            dead = M.abs().amax(dim=(2, 3)) == 0
            M[dead] = fresh[dead]
        n, its, delta = B.bp_batched(T, nb, parity, M, a.tol, a.max_iter)
        lnz = B.bp_batched.log_z
        if t < a.report:
            print(f"{t:3d}  mean {n.mean():.4f}  rounds {its}  ln Z {lnz:.3f}  largest off-diagonal share {B.bp_batched.offdiag_max:.4f}", flush=True)
            continue
        live = nb >= 0
        dg = torch.diagonal(M, dim1=2, dim2=3)
        share = 1.0 - (dg ** 2).sum(2) / (M ** 2).sum(dim=(2, 3)).clamp(min=1e-300)
        share[~live] = -1
        k = int(share.argmax()); s, d = divmod(k, 4)
        u = int(nb[s, d])
        ends, lam = bonds_of(a.dump, t)
        b = ends[(s, u)]
        lv = lam.get(b)
        cb = len(lv) if lv is not None else int((M[s, d].abs().amax(0) > 0).sum())
        Mab = M[s, d][:cb, :cb].cpu().numpy(); Mba = M[u, B.OPP[d]][:cb, :cb].cpu().numpy()
        ev = norm1(np.linalg.eigvals(Mab @ Mba).real)
        line = (f"{t:3d}  mean {n.mean():.4f}  rounds {its}  ln Z {lnz:.3f}  largest share {float(share.max()):.4f} at site "
                f"({s // nx},{s % nx}) dir {DIRS[d]} bond {b} chi {cb}")
        if lv is not None:
            l = np.sort(np.abs(lv))[::-1]
            gaps = l[:-1] / np.maximum(l[1:], 1e-300)
            j = int(gaps.argmin())
            d2 = np.abs(ev - norm1(lv ** 2)).max(); d4 = np.abs(ev - norm1(lv ** 4)).max(); d1 = np.abs(ev - norm1(lv)).max()
            line += (f"  bond vector top3 {l[0]:.3f} {l[1]:.3f} {l[2]:.3f}  closest pair #{j},{j+1} ratio {gaps[j]:.4f} "
                     f"({l[j]:.4f},{l[j+1]:.4f})  eig(MabMba) vs L, L^2, L^4: {d1:.4f} {d2:.4f} {d4:.4f}  top eig {ev[0]:.3f} {ev[1]:.3f} {ev[2]:.3f}")
        print(line, flush=True)
        if t in zero:
            M2 = torch.diag_embed(torch.diagonal(M, dim1=2, dim2=3)).clone()
            M2 = M2 / torch.einsum("sdii->sd", M2).clamp(min=1e-300)[:, :, None, None]
            n2, its2, _ = B.bp_batched(T, nb, parity, M2, a.tol, a.max_iter)
            print(f"     restart from the diagonal parts at step {t}: mean {n2.mean():.4f} (chain {n.mean():.4f}), rounds {its2}, "
                  f"ln Z {B.bp_batched.log_z:.3f}, largest share {B.bp_batched.offdiag_max:.4f}, "
                  f"largest site difference from the chain {abs(n2 - n).max():.2e}", flush=True)
        del T


if __name__ == "__main__":
    main()
