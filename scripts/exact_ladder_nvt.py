#!/usr/bin/env python3
"""Exact references for the Pauli weight n(v,t) on a two-row ladder, from saved site tensors.

The norm BP of the program estimates n(v,t) on the ENTRYWISE-SQUARED network (psi^2, bond
dimension chi). The true sum of squared coefficients is the DOUBLE-LAYER network (psi x psi,
bond dimension chi^2). On a ladder both can be contracted exactly, column by column:

  A  exact contraction of the psi^2 network       (what the BP approximates)
  B  exact contraction of the double-layer network (the true n(v,t) of the stored state)

Tensors: NV_DUMP_DIR=dir NV_DUMP_STEPS=a-b ./main_split_rect2x{NX}_k1 ...  (include/strips.hpp).

Usage (from the repo root):
  python3 scripts/exact_ladder_nvt.py --dump logs/repro_fixed/normbp/dump_chi10 \
      --log logs/repro_fixed/normbp/ladder_2x41_chi10_dump.log --steps 44-56 [--no-double]
Prints, per step: mean of n over the sites for BP (from the log), A and B, the sum of the
weights, and the largest |difference| between the maps.
"""
import argparse
import numpy as np

D = 4


def load(dump, step):
    """site tensors as arrays [L, R, V, p] (missing L or R has dimension 1)."""
    lines = [l.split() for l in open(f"{dump}/tensors_{step}.txt")]
    head = lines[0]
    nx, ny, nb = int(head[head.index("nx") + 1]), int(head[head.index("ny") + 1]), int(head[-1])
    assert ny == 2, "ladder only"
    raw = np.fromfile(f"{dump}/psi_{step}.bin", dtype=np.float32 if nb == 4 else np.float64)
    nh = ny * (nx - 1)
    out, pos = {}, 0
    for q in lines[1:]:
        if q[0] in ("#", "B"):
            continue
        v, deg = int(q[0]), int(q[1])
        modes = [(int(q[2 + 2 * k]), int(q[3 + 2 * k])) for k in range(deg)]
        dims = [m[1] for m in modes] + [D]
        n = int(np.prod(dims))
        t = raw[pos:pos + n].astype(np.float64).reshape(dims, order="F"); pos += n
        r, c = divmod(v, nx)
        want = {"L": r * (nx - 1) + c - 1 if c > 0 else None, "R": r * (nx - 1) + c if c < nx - 1 else None,
                "V": nh + c}
        axes, shape = [], []
        for k in ("L", "R", "V"):
            ids = [i for i, m in enumerate(modes) if m[0] == want[k]]
            if ids:
                axes.append(ids[0])
        t = np.transpose(t, axes + [deg])
        full = []
        it = iter(t.shape[:-1])
        for k in ("L", "R", "V"):
            full.append(next(it) if want[k] is not None else 1)
        out[v] = t.reshape(full + [D])
    assert pos == raw.size, (pos, raw.size)
    return nx, out


def sel(t, s):
    """Pauli index summed (s=None) is handled by the callers; s=0 keeps the identity only."""
    return t if s is None else t[..., s:s + 1]


# ── A: psi^2 network ─────────────────────────────────────────────────────────
def colA(top, bot, st, sb):
    wt = (sel(top, st) ** 2).sum(-1)            # [l1, r1, v]
    wb = (sel(bot, sb) ** 2).sum(-1)            # [l2, r2, v]
    return np.einsum("arv,bsv->abrs", wt, wb)   # [l1, l2, r1, r2]


def exactA(nx, psi):
    cols = [colA(psi[c], psi[nx + c], None, None) for c in range(nx)]
    L = [np.ones((1, 1))]
    for c in range(nx):
        x = np.einsum("ab,abrs->rs", L[-1], cols[c]); L.append(x)
    R = [np.ones((1, 1))]
    for c in reversed(range(nx)):
        x = np.einsum("abrs,rs->ab", cols[c], R[0]); R.insert(0, x)
    Z = float(L[nx].sum())
    n = np.zeros(2 * nx)
    for c in range(nx):
        for row, (st, sb) in enumerate(((0, None), (None, 0))):
            wI = np.einsum("ab,abrs,rs->", L[c], colA(psi[c], psi[nx + c], st, sb), R[c + 1])
            n[row * nx + c] = 1.0 - wI / Z
    return Z, n


# ── B: double layer ──────────────────────────────────────────────────────────
def colB_right(X, top, bot, st, sb):
    """X[l1, l1', l2, l2'] -> [r1, r1', r2, r2']: one column applied from the left."""
    t, b = sel(top, st), sel(bot, sb)
    y = np.tensordot(t, X, axes=([0], [0]))                 # [r1, v, p, l1', l2, l2']
    y = np.tensordot(t, y, axes=([0, 3], [3, 2]))           # [r1', v', r1, v, l2, l2']
    y = np.tensordot(b, y, axes=([0, 2], [4, 3]))           # [r2, q, r1', v', r1, l2']
    y = np.tensordot(b, y, axes=([0, 2, 3], [5, 3, 1]))     # [r2', r2, r1', r1]
    return np.transpose(y, (3, 2, 1, 0))


def colB_left(Y, top, bot, st, sb):
    """Y[r1, r1', r2, r2'] -> [l1, l1', l2, l2']: one column applied from the right."""
    t, b = sel(top, st), sel(bot, sb)
    flip = lambda a: np.transpose(a, (1, 0, 2, 3))          # swap L and R
    return colB_right(Y, flip(t), flip(b), None, None)


def exactB(nx, psi):
    L = [np.ones((1, 1, 1, 1))]
    for c in range(nx):
        L.append(colB_right(L[-1], psi[c], psi[nx + c], None, None))
    R = [np.ones((1, 1, 1, 1))]
    for c in reversed(range(nx)):
        R.insert(0, colB_left(R[0], psi[c], psi[nx + c], None, None))
    Z = float(L[nx].sum())
    n = np.zeros(2 * nx)
    for c in range(nx):
        for row, (st, sb) in enumerate(((0, None), (None, 0))):
            x = colB_right(L[c], psi[c], psi[nx + c], st, sb)
            n[row * nx + c] = 1.0 - float((x * R[c + 1]).sum()) / Z
    return Z, n


def bp_from_log(path):
    out = {}
    for line in open(path, errors="replace"):
        if line.startswith("PAULI_NLOC "):
            q = line.split()
            out[int(q[1])] = np.array(q[2:], float)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--steps", required=True, help="a-b")
    ap.add_argument("--no-double", action="store_true", help="skip the double-layer contraction")
    a = ap.parse_args()
    s0, s1 = (int(x) for x in a.steps.split("-"))
    bp = bp_from_log(a.log)
    print("step  mean n: BP      A (psi^2)  B (double)   sum of weights A / B     max|BP-A|  max|A-B|  max|BP-B|  max chi")
    for t in range(s0, s1 + 1):
        nx, psi = load(a.dump, t)
        chi = max(max(x.shape[:3]) for x in psi.values())
        ZA, nA = exactA(nx, psi)
        if a.no_double:
            ZB, nB = float("nan"), np.full_like(nA, np.nan)
        else:
            ZB, nB = exactB(nx, psi)
        b = bp[t]
        print(f"{t:4d}  {b.mean():10.4f} {nA.mean():10.4f} {nB.mean():10.4f}   {ZA:10.6f} / {ZB:10.6f}   "
              f"{abs(b - nA).max():9.2e} {abs(nA - nB).max():9.2e} {abs(b - nB).max():9.2e}   {chi}", flush=True)


if __name__ == "__main__":
    main()
