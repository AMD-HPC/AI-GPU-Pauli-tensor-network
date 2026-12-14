#!/usr/bin/env python3
"""Exact Pauli weight n(v,t) of the stored state on a strip of a few rows (2, 3, 4, ...), from
saved site tensors: the DOUBLE-LAYER network contracted column by column, no approximation.

Generalizes reference B of scripts/exact_ladder_nvt.py to NY rows. The boundary tensor has two
indices per row (one per copy), so it holds chi^(2 NY) numbers: 3 rows at chi=10, 4 rows at
chi=6 and 5 rows at chi=4 are about 1e6 each.

Tensors: NV_DUMP_DIR=dir NV_DUMP_STEPS=a-b ./main_split_rect{NY}x{NX}_k1 ...  (one strip).

Usage (inside the container, from the repo root):
  python3 scripts/exact_strip_nvt.py --dump DIR --log LOG --steps a-b [--every k] [--out maps.txt]
      [--device cuda:0]
Prints per step the mean of the map from the log and the exact one, the exact sum of the
weights, and the largest difference at a site; --out writes the exact maps (EXACT lines).
"""
import argparse
import numpy as np
import torch

D = 4


def load(dump, step, dev):
    """site tensors [L, R, U, Dn, p] with their own dimensions (absent bond: 1)."""
    lines = [l.split() for l in open(f"{dump}/tensors_{step}.txt")]
    head = lines[0]
    nx, ny, nbytes = int(head[head.index("nx") + 1]), int(head[head.index("ny") + 1]), int(head[-1])
    raw = np.fromfile(f"{dump}/psi_{step}.bin", dtype=np.float32 if nbytes == 4 else np.float64)
    ends = {int(q[1]): (int(q[2]), int(q[3])) for q in lines[1:] if q[0] == "B"}
    psi, pos = {}, 0
    for q in lines[1:]:
        if q[0] in ("#", "B", "L"):
            continue
        v, deg = int(q[0]), int(q[1])
        m = [(int(q[2 + 2 * k]), int(q[3 + 2 * k])) for k in range(deg)]
        dims = [x[1] for x in m] + [D]
        n = int(np.prod(dims))
        t = raw[pos:pos + n].astype(np.float64).reshape(dims, order="F"); pos += n
        axes = {}
        for ax, (b, _) in enumerate(m):
            u = [x for x in ends[b] if x != v][0]
            axes[{-1: 0, 1: 1, -nx: 2, nx: 3}[u - v]] = ax
        order = [axes[d] for d in range(4) if d in axes]
        t = np.transpose(t, order + [deg])
        shape = [t.shape[order.index(axes[d])] if d in axes else 1 for d in range(4)]
        psi[v] = torch.tensor(np.ascontiguousarray(t.reshape(shape + [D])), device=dev)
    assert pos == raw.size
    return nx, ny, psi


def column(X, tens, ny, only_identity=None):
    """X[a0, a0', a1, a1', ...] (2 ny indices) -> the same after one column. tens[k] = site of
    row k as [in, out, U, Dn, p]. only_identity = k keeps p = I at row k."""
    X = X.reshape(list(X.shape) + [1, 1])                      # vertical pair above row 0
    V, R, R2, DN, DN2, P = 2 * ny, 40, 41, 42, 43, 44
    for k in range(ny):
        t = tens[k][..., 0:1] if only_identity == k else tens[k]
        idx = list(range(2 * ny + 2))
        outA = [i for i in idx if i not in (2 * k, V)] + [R, DN, P]
        Y = torch.einsum(X, idx, t, [2 * k, R, V, DN, P], outA)
        outB = list(idx)
        outB[2 * k], outB[2 * k + 1], outB[V], outB[V + 1] = R, R2, DN, DN2
        X = torch.einsum(Y, outA, t, [2 * k + 1, R2, V + 1, DN2, P], outB)
    return X.reshape(X.shape[:-2])


def exact(nx, ny, psi):
    col = lambda c: [psi[k * nx + c] for k in range(ny)]
    flip = lambda ts: [t.transpose(0, 1) for t in ts]
    one = torch.ones([1] * (2 * ny), dtype=torch.float64, device=psi[0].device)
    L = [one]
    for c in range(nx):
        L.append(column(L[-1], col(c), ny))
    R = [one]
    for c in reversed(range(nx)):
        R.insert(0, column(R[0], flip(col(c)), ny))
    Z = float(L[nx].sum())
    n = np.zeros(nx * ny)
    for c in range(nx):
        for k in range(ny):
            x = column(L[c], col(c), ny, only_identity=k)
            n[k * nx + c] = 1.0 - float((x * R[c + 1]).sum()) / Z
    return Z, n


def program_maps(path):
    out = {}
    for line in open(path, errors="replace"):
        if line.startswith("PAULI_NLOC "):
            q = line.split()
            out[int(q[1])] = np.array(q[2:], float)
    return out


def self_test():
    """random 3 x 3 strip against the brute-force sum over all bond and Pauli indices."""
    rng = np.random.default_rng(1)
    nx = ny = 3; chi = 2
    psi = {}
    for v in range(9):
        r, c = divmod(v, nx)
        shape = [chi if c > 0 else 1, chi if c < nx - 1 else 1, chi if r > 0 else 1, chi if r < ny - 1 else 1, D]
        psi[v] = torch.tensor(rng.normal(size=shape))
    Z, n = exact(nx, ny, psi)
    # brute force: coefficient tensor c[p0..p8]
    ops, let = [], iter("abcdefghijklmnopqrstuvwxyz")
    h = {(r, c): next(let) for r in range(ny) for c in range(nx - 1)}
    vb = {(r, c): next(let) for r in range(ny - 1) for c in range(nx)}
    pl = [next(let) for _ in range(9)]
    sub = []
    for v in range(9):
        r, c = divmod(v, nx)
        t = psi[v].numpy()
        s = ""
        keep = []
        for d, (ok, name) in enumerate(((c > 0, h.get((r, c - 1))), (c < nx - 1, h.get((r, c))),
                                        (r > 0, vb.get((r - 1, c))), (r < ny - 1, vb.get((r, c))))):
            if ok:
                s += name
            else:
                t = np.take(t, 0, axis=len(s))
        ops.append(t); sub.append(s + pl[v])
    coef = np.einsum(",".join(sub) + "->" + "".join(pl), *ops)
    w = coef ** 2
    Zb = w.sum()
    nb = np.array([1.0 - np.take(w, 0, axis=v).sum() / Zb for v in range(9)])
    print(f"self test: Z {Z:.12f} vs {Zb:.12f}, largest difference of n {abs(n - nb).max():.2e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump"); ap.add_argument("--log"); ap.add_argument("--steps", help="a-b")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    s0, s1 = (int(x) for x in a.steps.split("-"))
    prog = program_maps(a.log)
    fout = open(a.out, "w") if a.out else None
    print("step  mean n: program   exact    sum of weights (exact)   largest site difference   max chi")
    for t in range(s0, s1 + 1, a.every):
        nx, ny, psi = load(a.dump, t, a.device)
        chi = max(max(x.shape[:4]) for x in psi.values())
        Z, n = exact(nx, ny, psi)
        p = prog.get(t)
        pm = f"{p.mean():10.4f}" if p is not None else "       nan"
        dd = f"{abs(p - n).max():10.3f}" if p is not None else "       nan"
        print(f"{t:4d}  {pm} {n.mean():10.4f}   {Z:12.6f}            {dd}                 {chi}", flush=True)
        if fout:
            fout.write(f"EXACT {t} " + " ".join(f"{x:.7e}" for x in n) + "\n"); fout.flush()
        del psi
    if fout:
        fout.close()


if __name__ == "__main__":
    main()
