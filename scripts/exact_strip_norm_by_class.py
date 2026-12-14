#!/usr/bin/env python3
"""Where does the exact norm of the stored state change? For a strip run made with
NV_DUMP_CLASSES=1 (tensors after every colour class and after the kick), contract exactly

  Z     = sum over all Pauli strings of c_P^2   (double layer; 1 for a unitary evolution)
  C     = coefficient of the source operator    (single layer, Z at the source, I elsewhere)

after each colour class of each step, and print the largest discarded weight among the gates of
that class (GATE lines of a run with NV_GATE_LOG=1).

Usage (inside the container, from the repo root):
  python3 scripts/exact_strip_norm_by_class.py --dump DIR --log LOG --steps a-b --source V
      [--reverse-rows] [--device cpu]
--source is the 0-based site of the source. --reverse-rows contracts the rows of a column in
the opposite order (a check of the contraction).
"""
import argparse
import re
import sys
import numpy as np
import torch
sys.path.insert(0, "scripts")
import exact_strip_nvt as E


def load(dump, tag, dev):
    """exact_strip_nvt.load for a file tensors_<tag>.txt / psi_<tag>.bin"""
    return E.load(dump, tag, dev)


def flip_rows(nx, ny, psi):
    out = {}
    for v, t in psi.items():
        r, c = divmod(v, nx)
        out[(ny - 1 - r) * nx + c] = t.transpose(2, 3).contiguous()   # swap U and Dn
    return out


def exact_Z(nx, ny, psi):
    L = torch.ones([1] * (2 * ny), dtype=torch.float64, device=psi[0].device)
    for c in range(nx):
        L = E.column(L, [psi[k * nx + c] for k in range(ny)], ny)
    return float(L.sum())


def exact_C(nx, ny, psi, source):
    """single layer: every site with p = I (index 0) except the source with p = Z (index 3)."""
    L = torch.ones([1] * ny, dtype=torch.float64, device=psi[0].device)
    for c in range(nx):
        X = L.reshape(list(L.shape) + [1])                      # vertical bond above row 0
        V, R, DN = ny, 40, 41
        for k in range(ny):
            v = k * nx + c
            t = psi[v][..., 3 if v == source else 0]            # [l, r, u, d]
            idx = list(range(ny + 1))
            out = list(idx); out[k] = R; out[V] = DN
            X = torch.einsum(X, idx, t, [k, R, V, DN], out)
        L = X.reshape(X.shape[:-1])
    return float(L.sum())


def gate_log(path):
    """{(step, colour): (largest discarded weight, its bond, sites)}"""
    out, key = {}, None
    for line in open(path, errors="replace"):
        if line.startswith("[class] step"):
            q = line.split(); key = (int(q[2]), int(q[4]))
        elif line.startswith("GATE ") and key is not None:
            q = line.split()
            d = float(q[q.index("discarded") + 1])
            if key not in out or d > out[key][0]:
                out[key] = (d, int(q[2]), int(q[4]), int(q[5]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True); ap.add_argument("--log", required=True)
    ap.add_argument("--steps", required=True); ap.add_argument("--source", type=int, required=True)
    ap.add_argument("--reverse-rows", action="store_true")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    s0, s1 = (int(x) for x in a.steps.split("-"))
    gl = gate_log(a.log)
    cn = {}
    for line in open(a.log, errors="replace"):
        if line.startswith("C_NL "):
            q = line.split(); cn[int(q[1])] = float(q[2])
    print("step  after      exact Z        exact C      largest discarded weight in the class (bond, sites)")
    for t in range(s0, s1 + 1):
        for tag, name in (("_c0", "colour 0"), ("_c1", "colour 1"), ("_c2", "colour 2"), ("_c3", "colour 3"), ("", "kick")):
            try:
                nx, ny, psi = load(a.dump, f"{t}{tag}", a.device)
            except FileNotFoundError:
                continue
            src = a.source
            if a.reverse_rows:
                psi = flip_rows(nx, ny, psi)
                r, c = divmod(src, nx); src = (ny - 1 - r) * nx + c
            Z = exact_Z(nx, ny, psi)
            C = exact_C(nx, ny, psi, src)
            g = gl.get((t, int(tag[2])) if tag else None)
            extra = f"   {g[0]:.3e} (bond {g[1]}, sites {g[2]}-{g[3]})" if g else (f"   program C(t) {cn[t]:+.6f}" if not tag and t in cn else "")
            print(f"{t:4d}  {name:9s}  {Z:12.6g}  {C:+12.6f}{extra}", flush=True)


if __name__ == "__main__":
    main()
