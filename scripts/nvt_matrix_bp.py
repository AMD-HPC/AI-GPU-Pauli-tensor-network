#!/usr/bin/env python3
"""Pauli weight n(v,t) from saved site tensors, by a belief propagation on the DOUBLE LAYER
(matrix messages), for any rectangular lattice.

The program's norm BP uses the entrywise-squared tensors with diagonal messages. This is the
same BP with the full chi x chi message on every directed bond:

  M_out[i,i'] ~ sum_p sum psi[i,j,k,l;p] psi[i',j',k',l';p] M_a[j,j'] M_b[k,k'] M_c[l,l']
  n(v) = 1 - w_I / sum_p w_p,   w_p = sum psi[..;p] psi[..';p] prod M_in

Tensors: NV_DUMP_DIR=dir NV_DUMP_STEPS=a-b ./main_split_rect{NY}x{NX}_k1 ...  (one strip).

Usage (inside the container, from the repo root):
  python3 scripts/nvt_matrix_bp.py --dump logs/repro_fixed/normbp/dump21_chi20 \
      --log logs/repro_fixed/normbp/21x21_k1_chi20_c10_10_dump.log --steps 1-40 \
      [--start warm|cold] [--out file.txt] [--device cuda:1]
Prints per step the mean of the map from the program and from the matrix-message BP, the
sweeps and the largest difference at a site; --out also writes the maps (NLOC2 lines).
"""
import argparse
import numpy as np
import torch

D = 4


def load(dump, step, dev):
    lines = [l.split() for l in open(f"{dump}/tensors_{step}.txt")]
    head = lines[0]
    nx, ny, nb = int(head[head.index("nx") + 1]), int(head[head.index("ny") + 1]), int(head[-1])
    raw = np.fromfile(f"{dump}/psi_{step}.bin", dtype=np.float32 if nb == 4 else np.float64)
    psi, modes, pos = {}, {}, 0
    for q in lines[1:]:
        if q[0] in ("#", "B"):
            continue
        v, deg = int(q[0]), int(q[1])
        m = [(int(q[2 + 2 * k]), int(q[3 + 2 * k])) for k in range(deg)]
        dims = [x[1] for x in m] + [D]
        n = int(np.prod(dims))
        t = raw[pos:pos + n].reshape(dims, order="F"); pos += n
        psi[v] = torch.tensor(np.ascontiguousarray(t), dtype=torch.float64, device=dev)
        modes[v] = [x[0] for x in m]                 # bond id of each tensor mode
    assert pos == raw.size
    return nx, ny, psi, modes


def bp(psi, modes, msgs, tol, max_iter):
    """msgs[(bond, v)] = message INTO site v along that bond (chi x chi)."""
    ends = {}
    for v, ms in modes.items():
        for b in ms:
            ends.setdefault(b, []).append(v)
    dev = next(iter(psi.values())).device
    for v, ms in modes.items():
        for ax, b in enumerate(ms):
            d = psi[v].shape[ax]
            m = msgs.get((b, v))
            if m is None or m.shape[0] != d:
                msgs[(b, v)] = torch.eye(d, dtype=torch.float64, device=dev) / d

    def absorbed(v, skip):
        x = psi[v]
        for ax, b in enumerate(modes[v]):
            if ax == skip:
                continue
            x = torch.movedim(torch.tensordot(msgs[(b, v)], x, dims=([1], [ax])), 0, ax)
        return x

    its, delta = 0, 0.0
    for its in range(1, max_iter + 1):
        delta = 0.0
        for v in psi:
            nd = psi[v].dim()
            for ax, b in enumerate(modes[v]):
                other = [u for u in ends[b] if u != v]
                if not other:
                    continue
                w = other[0]
                x = absorbed(v, ax)
                rest = [k for k in range(nd) if k != ax]
                m = torch.tensordot(x, psi[v], dims=(rest, rest))
                m = 0.5 * (m + m.T)
                m = m / torch.trace(m)
                delta = max(delta, float((m - msgs[(b, w)]).abs().max()))
                msgs[(b, w)] = m
        if delta < tol:
            break
    n = np.zeros(len(psi))
    for v in psi:
        x = absorbed(v, None)
        tot = float((x * psi[v]).sum())
        wI = float((x[..., 0] * psi[v][..., 0]).sum())
        n[v] = 1.0 - wI / tot
    return n, its, delta


def program_maps(path):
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
    ap.add_argument("--start", choices=["warm", "cold"], default="warm")
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    s0, s1 = (int(x) for x in a.steps.split("-"))
    prog = program_maps(a.log)
    fout = open(a.out, "w") if a.out else None
    msgs = {}
    print(f"# matrix-message BP on the double layer, start={a.start}, tol={a.tol}, device={a.device}")
    print("step  mean n: program  matrix BP   largest site difference   sweeps  last delta  max chi")
    for t in range(s0, s1 + 1):
        nx, ny, psi, modes = load(a.dump, t, a.device)
        if a.start == "cold":
            msgs = {}
        n, its, delta = bp(psi, modes, msgs, a.tol, a.max_iter)
        p = prog.get(t)
        chi = max(max(x.shape[:-1]) for x in psi.values())
        pm = f"{p.mean():10.4f}" if p is not None else "       nan"
        dd = f"{abs(p - n).max():10.3f}" if p is not None else "       nan"
        print(f"{t:4d}  {pm}   {n.mean():10.4f}   {dd}                {its:5d}   {delta:9.2e}   {chi}", flush=True)
        if fout:
            fout.write(f"NLOC2 {t} " + " ".join(f"{x:.7e}" for x in n) + "\n"); fout.flush()
        del psi
    if fout:
        fout.close()


if __name__ == "__main__":
    main()
