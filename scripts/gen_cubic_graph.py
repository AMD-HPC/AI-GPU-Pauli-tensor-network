#!/usr/bin/env python3
"""
gen_cubic_graph.py — Generate graph JSON for a cubic NX×NY×NZ lattice.

Usage:
    python3 scripts/gen_cubic_graph.py NX NY NZ [out.json]

Output format matches build_ptm.py's load_graph() expectation:
  {"edges": [{"edge": [[u+1,0],[v+1,0]], "coupling": -1.0}, ...]}

Site indexing (0-based): s = z*NX*NY + y*NX + x  (same as cubic_3x3x3.hpp)
Coupling: -1.0 (isotropic, J=1 Heisenberg) for all bonds.
"""

import json, sys

def main():
    if len(sys.argv) < 4:
        print("Usage: gen_cubic_graph.py NX NY NZ [out.json]", file=sys.stderr)
        sys.exit(1)
    NX, NY, NZ = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    out = sys.argv[4] if len(sys.argv) > 4 else f"scripts/data/cubic_{NX}x{NY}x{NZ}.json"

    def sid(x, y, z): return z * NX * NY + y * NX + x

    edges = []
    # X-bonds
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX - 1):
                u, v = sid(x, y, z), sid(x+1, y, z)
                edges.append({"edge": [[u+1, 0], [v+1, 0]], "coupling": -1.0})
    # Y-bonds
    for z in range(NZ):
        for y in range(NY - 1):
            for x in range(NX):
                u, v = sid(x, y, z), sid(x, y+1, z)
                edges.append({"edge": [[u+1, 0], [v+1, 0]], "coupling": -1.0})
    # Z-bonds
    for z in range(NZ - 1):
        for y in range(NY):
            for x in range(NX):
                u, v = sid(x, y, z), sid(x, y, z+1)
                edges.append({"edge": [[u+1, 0], [v+1, 0]], "coupling": -1.0})

    n_bonds = (NX-1)*NY*NZ + NX*(NY-1)*NZ + NX*NY*(NZ-1)
    assert len(edges) == n_bonds, f"{len(edges)} != {n_bonds}"

    import os; os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w') as f:
        json.dump({"edges": edges}, f)
    print(f"Written {out}  ({NX}×{NY}×{NZ}: {NX*NY*NZ} sites, {n_bonds} bonds)")

if __name__ == "__main__":
    main()
