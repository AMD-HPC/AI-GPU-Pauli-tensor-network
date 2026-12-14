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
      [--start warm|cold] [--out file.txt] [--device cuda:1] [--engine batched|site] [--damp 1.0]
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
        if q[0] in ("#", "B", "L"):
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


# ── batched engine: every site padded to [chi, chi, chi, chi, 4] in the order L, R, U, D ────
OPP = (1, 0, 3, 2)
SUBS = {0: "sabcdp,saA->sAbcdp", 1: "sabcdp,sbB->saBcdp", 2: "sabcdp,scC->sabCdp", 3: "sabcdp,sdD->sabcDp"}
OUTS = {0: "sabcdp,sAbcdp->saA", 1: "sabcdp,saBcdp->sbB", 2: "sabcdp,sabCdp->scC", 3: "sabcdp,sabcDp->sdD"}


def load_batched(dump, step, dev):
    """T[site, L, R, U, D, p] zero-padded to the largest bond dimension; nb[site, dir] = neighbor or -1."""
    lines = [l.split() for l in open(f"{dump}/tensors_{step}.txt")]
    head = lines[0]
    nx, ny, nbytes = int(head[head.index("nx") + 1]), int(head[head.index("ny") + 1]), int(head[-1])
    raw = np.fromfile(f"{dump}/psi_{step}.bin", dtype=np.float32 if nbytes == 4 else np.float64)
    ends = {int(q[1]): (int(q[2]), int(q[3])) for q in lines[1:] if q[0] == "B"}
    sites, pos, chi = [], 0, 1
    for q in lines[1:]:
        if q[0] in ("#", "B", "L"):
            continue
        v, deg = int(q[0]), int(q[1])
        m = [(int(q[2 + 2 * k]), int(q[3 + 2 * k])) for k in range(deg)]
        dims = [x[1] for x in m] + [D]
        n = int(np.prod(dims))
        sites.append((v, m, raw[pos:pos + n].reshape(dims, order="F"))); pos += n
        chi = max([chi] + [x[1] for x in m])
    assert pos == raw.size
    N = nx * ny
    T = np.zeros((N, chi, chi, chi, chi, D))
    nb = -np.ones((N, 4), dtype=np.int64)
    for v, m, t in sites:
        axes = {}
        for ax, (b, _) in enumerate(m):
            u = [x for x in ends[b] if x != v][0]
            d = {-1: 0, 1: 1, -nx: 2, nx: 3}[u - v]
            axes[d] = ax; nb[v, d] = u
        order = [axes[d] for d in range(4) if d in axes]
        t = np.transpose(t, order + [len(m)])
        shape = [t.shape[order.index(axes[d])] if d in axes else 1 for d in range(4)]
        t = t.reshape(shape + [D])
        T[v, :shape[0], :shape[1], :shape[2], :shape[3], :] = t
    parity = np.array([(v // nx + v % nx) % 2 for v in range(N)])
    return nx, ny, chi, torch.tensor(T, device=dev), torch.tensor(nb, device=dev), parity


def bp_batched(T, nb, parity, M, tol, max_iter, damp=1.0, sym=True, diag=False):
    """M[site, dir] = message INTO the site from direction dir (chi x chi). Checkerboard sweeps:
    the even sites send, then the odd sites send. Returns n(v), sweeps, last change."""
    N, chi = T.shape[0], T.shape[1]
    groups = [torch.tensor(np.where(parity == k)[0], device=T.device) for k in (0, 1)]
    Tg = [T[g] for g in groups]

    def absorbed(Ts, Ms, skip):
        x = Ts
        for d in range(4):
            if d != skip:
                x = torch.einsum(SUBS[d], x, Ms[:, d])
        return x

    its, delta = 0, 0.0
    for its in range(1, max_iter + 1):
        delta = 0.0
        for g, Ts in zip(groups, Tg):
            Ms = M[g]
            for d in range(4):
                tgt = nb[g, d]
                ok = tgt >= 0
                m = torch.einsum(OUTS[d], absorbed(Ts, Ms, d), Ts)[ok]
                if diag:               # the chi BP: the same update with diagonal messages
                    m = torch.diag_embed(torch.diagonal(m, dim1=1, dim2=2))
                if sym:
                    m = 0.5 * (m + m.transpose(1, 2))
                m = m / torch.einsum("sii->s", m)[:, None, None]
                old = M[tgt[ok], OPP[d]]
                if damp < 1.0:
                    m = damp * m + (1.0 - damp) * old
                delta = max(delta, float((m - old).abs().max()))
                M[tgt[ok], OPP[d]] = m
        if delta < tol:
            break
    n = torch.zeros(N, dtype=T.dtype, device=T.device)
    Z = torch.zeros(N, dtype=T.dtype, device=T.device)
    for g, Ts in zip(groups, Tg):
        w = torch.einsum("sabcdp,sabcdp->sp", absorbed(Ts, M[g], None), Ts)
        n[g] = 1.0 - w[:, 0] / w.sum(1)
        Z[g] = w.sum(1)
    # Bethe estimate of the sum of the weights: prod_v Z_v / prod_b Z_b (should be of order 1)
    logz = float(torch.log(Z.abs()).sum())
    for d in (1, 3):
        ok = nb[:, d] >= 0
        zb = (M[ok, d] * M[nb[ok, d], OPP[d]]).sum(dim=(1, 2))
        logz -= float(torch.log(zb.abs()).sum())
    bp_batched.log_z = logz
    # share of the off-diagonal entries in the messages: sum of squares off the diagonal over
    # the sum of squares of all entries (0 for the diagonal BP of the squared network)
    live = nb >= 0
    diag = torch.diagonal(M, dim1=2, dim2=3)
    tot = (M ** 2).sum(dim=(2, 3))[live].sum()
    bp_batched.offdiag = float(1.0 - (diag ** 2).sum(dim=2)[live].sum() / tot)
    # the same share message by message: its largest value (a lattice-wide share is diluted by
    # the many bonds the wave has not reached)
    per = 1.0 - (diag ** 2).sum(dim=2)[live] / (M ** 2).sum(dim=(2, 3))[live]
    bp_batched.offdiag_max = float(per.max())
    # smallest eigenvalue of a message, relative to its trace (a true environment is positive
    # semidefinite, so a clearly negative value marks an unphysical solution)
    ml = M[live]
    ev = torch.linalg.eigvalsh(0.5 * (ml + ml.transpose(1, 2)).cpu())
    bp_batched.mineig = float(ev.min())
    return n.cpu().numpy(), its, delta


def trigger(T, nb, parity, M):
    """One matrix update from the (diagonal) messages M, without storing it. For every message
    r = |off-diagonal part| / |message| (Frobenius). The diagonal of that update is the chi BP's
    own update, so r is the part the squared network drops. Returns max and 95th percentile."""
    groups = [torch.tensor(np.where(parity == k)[0], device=T.device) for k in (0, 1)]
    rs = []
    for g in groups:
        Ts, Ms = T[g], M[g]
        for d in range(4):
            x = Ts
            for e in range(4):
                if e != d:
                    x = torch.einsum(SUBS[e], x, Ms[:, e])
            ok = nb[g, d] >= 0
            m = torch.einsum(OUTS[d], x, Ts)[ok]
            dg = torch.diagonal(m, dim1=1, dim2=2)
            tot = (m ** 2).sum(dim=(1, 2))
            rs.append(torch.sqrt(torch.clamp(1.0 - (dg ** 2).sum(1) / tot, min=0.0)))
    r = torch.cat(rs)
    return float(r.max()), float(torch.quantile(r, 0.95))


def identity_messages(T, nb):
    """identity on the block of the bond dimension actually used; absent bonds get a single 1."""
    N, chi = T.shape[0], T.shape[1]
    M = torch.zeros((N, 4, chi, chi), dtype=T.dtype, device=T.device)
    for d in range(4):
        other = [k + 1 for k in range(4) if k != d] + [5]
        used = (T.abs().amax(dim=other) > 0).to(T.dtype)          # [N, chi]
        M[:, d] = torch.diag_embed(used / used.sum(1, keepdim=True))
    return M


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
    ap.add_argument("--engine", choices=["batched", "site"], default="batched",
                    help="batched: all sites at once, checkerboard order (fast); site: one message at a time")
    ap.add_argument("--no-sym", action="store_true", help="batched engine: do not symmetrize the messages")
    ap.add_argument("--chi-bp", action="store_true",
                    help="batched engine: the chi BP (diagonal messages) in place of the chi x chi BP, and "
                         "after it the trigger r of one matrix update from those messages (CF, 11 Dec)")
    ap.add_argument("--reset-changed", action="store_true",
                    help="batched engine, warm start: identity message on every bond whose dimension changed")
    ap.add_argument("--single", action="store_true", help="batched engine: single precision, as the program")
    ap.add_argument("--damp", type=float, default=1.0, help="batched engine: new = damp*update + (1-damp)*old")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    s0, s1 = (int(x) for x in a.steps.split("-"))
    prog = program_maps(a.log)
    fout = open(a.out, "w") if a.out else None
    msgs, M = {}, None
    print(f"# matrix-message BP on the double layer, engine={a.engine}, start={a.start}, tol={a.tol}, "
          f"damp={a.damp}, device={a.device}")
    print("step  mean n: program  matrix BP   largest site difference   sweeps  last delta  max chi")
    for t in range(s0, s1 + 1):
        if a.engine == "site":
            nx, ny, psi, modes = load(a.dump, t, a.device)
            if a.start == "cold":
                msgs = {}
            n, its, delta = bp(psi, modes, msgs, a.tol, a.max_iter)
            chi = max(max(x.shape[:-1]) for x in psi.values())
            del psi
        else:
            nx, ny, chi, T, nb, parity = load_batched(a.dump, t, a.device)
            if a.single:
                T = T.float()
            fresh = identity_messages(T, nb)
            if a.start == "cold" or M is None or M.shape != fresh.shape:
                M = fresh
            else:                      # warm start; a bond that has just grown keeps the old block
                dead = M.abs().amax(dim=(2, 3)) == 0
                if a.reset_changed:    # as the program does: a bond that changed dimension restarts
                    dead = dead | ((fresh != 0).sum(dim=(2, 3)) != prev_dims)
                M[dead] = fresh[dead]
            prev_dims = (fresh != 0).sum(dim=(2, 3))
            n, its, delta = bp_batched(T, nb, parity, M, a.tol, a.max_iter, a.damp, not a.no_sym, a.chi_bp)
            trig = "   r max %.4f  r 95%% %.4f" % trigger(T, nb, parity, M) if a.chi_bp else ""
            del T
        p = prog.get(t)
        pm = f"{p.mean():10.4f}" if p is not None else "       nan"
        dd = f"{abs(p - n).max():10.3f}" if p is not None else "       nan"
        lz = (f"   ln Z_Bethe {bp_batched.log_z:9.4f}   offdiag {bp_batched.offdiag:.4f} (max {bp_batched.offdiag_max:.4f})   mineig {bp_batched.mineig:+.1e}" + trig
              if a.engine == "batched" else "")
        print(f"{t:4d}  {pm}   {n.mean():10.4f}   {dd}                {its:5d}   {delta:9.2e}   {chi}{lz}", flush=True)
        if fout:
            fout.write(f"NLOC2 {t} " + " ".join(f"{x:.7e}" for x in n) + "\n"); fout.flush()
    if fout:
        fout.close()


if __name__ == "__main__":
    main()
