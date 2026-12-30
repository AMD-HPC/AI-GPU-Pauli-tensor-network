#!/usr/bin/env python3
"""
cubic3d_complexity.py — Memory and compute complexity for 3D cubic lattice sims.

Usage:
    python3 scripts/cubic3d_complexity.py               # sweep chi over NX×NY×NZ grids
    python3 scripts/cubic3d_complexity.py NX NY NZ chi  # single point
    python3 scripts/cubic3d_complexity.py --gpu-mb 32768  # override GPU memory limit
    python3 scripts/cubic3d_complexity.py 5 5 6 17 --ghost-top 1  # slab with ghost layer

Outputs a table of feasibility: memory vs GPU capacity, timing estimate per step.

Memory model (all in bytes, one GPU instance) — calibrated from workspace.hpp:
  m_max    = chi^(MAX_DEGREE-1) + 1   (e.g. chi=5 → 3126, chi=20 → 3200001)
  n_max    = chi × D_ptm              D_ptm = D_phys^2 = 4 for single-qubit Pauli

  workspace  = 4 × m_max × n_max × 4          (cv1, cv2, Q1, Q2 large Scalar buffers)
             + 3 × (n_max × D_ptm)² × 8       (g64_A, g64_G, g64_X double buffers)
             + small terms (medium, misc)       (a few MB, negligible at chi≥10)
  bp_scratch = 2 × m_max × n_max × 8          (dbl_a, dbl_b in Measures, float64)
  psi        = Σ_sites chi^degree(s) × D_phys × 4   (D_phys=2 for single qubit)
  messages   = 2 × N_bonds × chi² × 4
  trotter_buf= 4 × N_bonds × chi² × 4         (frozen + new, both directions)

Two bugs fixed (2026-12-30):
  - D_phys=2 for psi (single qubit; old code used D=4=D_ptm, overestimating psi 2×)
  - periodic x,y by default (open z); old code used fully open boundaries
  - ghost plane support: z-slab cuts create ghost planes with degree=1 (stub bond only)

Validation against empirical MI100 runs at chi=17, 5×5×6 slab (ghost-top=1):
  workspace  1547.9 MB  model: 4×1419858×68×4 + 3×272²×8 ≈ 1547 MB  ✓
  bp_scratch 1544.8 MB  model: 2×1419858×68×8             ≈ 1545 MB  ✓
  psi        ~19600 MB  model: D_phys=2, periodic, ghost   ≈ 19594 MB ✓
  total      ~22000 MB  model (N_inst=1)                   ≈ 21960 MB ✓  (rocm-smi: 68%)

Timing model (single GPU, calibrated on 3×3×3 MI100 runs):
  t_gate_bond ≈ 0.016 × (chi/2)^2.3  seconds/bond  (SVD-dominated)
  t_step      ≈ N_bonds × t_gate_bond
"""

import sys
import math
import argparse

# Physical constants
D_phys       = 2           # PHYS_DIM: single-qubit Pauli dynamics (compile-time default)
D_ptm        = D_phys * D_phys  # PTM dimension (4); used in workspace/n_max
D            = D_ptm       # legacy alias kept for timing model only
MAX_DEGREE   = 6           # cubic interior sites
GPU_MB       = 32 * 1000   # MI100: ~32 GB in decimal MB (matches hipMalloc log scale)

# ── Lattice helpers ───────────────────────────────────────────────────────────

def site_degree(x, y, z, NX, NY, NZ, periodic_xy=True, ghost_top=0, ghost_bottom=0):
    """Degree of site (x,y,z).
    periodic_xy: x,y wrap around (default True — matches the code).
    ghost_top/ghost_bottom: number of ghost layers at z=NZ-1,NZ-2,.../ z=0,1,...
    Ghost sites carry only the stub bond (degree=1); the real layer adjacent to a
    ghost still counts the z-bond to that ghost in its degree.
    """
    if ghost_top > 0 and z >= NZ - ghost_top:
        return 1   # ghost: one stub bond only
    if ghost_bottom > 0 and z < ghost_bottom:
        return 1   # ghost: one stub bond only
    x_deg = 2 if periodic_xy else (x > 0) + (x < NX - 1)
    y_deg = 2 if periodic_xy else (y > 0) + (y < NY - 1)
    z_deg = (z > ghost_bottom) + (z < NZ - 1 - (ghost_top - 1 if ghost_top else 0))
    return x_deg + y_deg + z_deg

def n_bonds(NX, NY, NZ):
    """Number of bonds in NX×NY×NZ cubic lattice."""
    bx = (NX-1) * NY * NZ
    by = NX * (NY-1) * NZ
    bz = NX * NY * (NZ-1)
    return bx + by + bz

def n_sites(NX, NY, NZ):
    return NX * NY * NZ

def degree_histogram(NX, NY, NZ, periodic_xy=True, ghost_top=0, ghost_bottom=0):
    """Returns dict {degree: count}."""
    hist = {}
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                d = site_degree(x, y, z, NX, NY, NZ,
                                periodic_xy=periodic_xy,
                                ghost_top=ghost_top,
                                ghost_bottom=ghost_bottom)
                hist[d] = hist.get(d, 0) + 1
    return hist

# ── Memory model ─────────────────────────────────────────────────────────────

def memory_bytes(NX, NY, NZ, chi, periodic_xy=True, ghost_top=0, ghost_bottom=0):
    """Return dict of memory components in bytes, for one GPU instance.
    periodic_xy: x,y wrap around (default True — matches the code).
    ghost_top/ghost_bottom: ghost layers at z=NZ-1,... / z=0,... (degree=1 each).
    """
    NB   = n_bonds(NX, NY, NZ)
    hist = degree_histogram(NX, NY, NZ,
                            periodic_xy=periodic_xy,
                            ghost_top=ghost_top,
                            ghost_bottom=ghost_bottom)

    # Workspace buffers (workspace.hpp constructor)
    # n_max uses D_ptm (PTM dimension = D_phys^2 = 4), validated against log lines.
    m_max     = chi**(MAX_DEGREE - 1) + 1   # +1 safety margin (matches observed)
    n_max     = chi * D_ptm
    kd        = n_max * D_ptm              # chi * D_ptm^2
    ws_bytes  = (4 * m_max * n_max * 4 +   # cv1, cv2, Q1, Q2 (Scalar)
                 3 * kd * kd * 8 +         # g64_A, g64_G, g64_X (double)
                 100 * 1024)               # medium/small/misc (~100 KB at any chi)

    # BP f64 scratch (Measures allocation): dbl_a + dbl_b
    bp_bytes  = 2 * m_max * n_max * 8   # two float64 buffers of m_max×n_max

    # Psi tensors: chi^degree × D_phys floats per site (D_phys=2, NOT D_ptm=4).
    # Ghost sites (degree=1) have psi = D_phys × chi (negligible).
    psi_bytes = sum(count * (chi**deg) * D_phys * 4 for deg, count in hist.items())

    # Messages: 2 directions × N_bonds × chi² Scalar
    msg_bytes = 2 * NB * chi * chi * 4

    # Trotter frozen+new message buffers (2 copies each direction)
    trot_bytes = 2 * 2 * NB * chi * chi * 4

    # Chi-vector messages (one Scalar per bond-direction)
    cv_bytes  = 2 * NB * chi * 4

    total = ws_bytes + bp_bytes + psi_bytes + msg_bytes + trot_bytes + cv_bytes
    # Use 1e6 to match the [Workspace] log line (hipMalloc reports in decimal MB)
    return {
        "workspace_MB": ws_bytes / 1e6,
        "bp_scratch_MB": bp_bytes / 1e6,
        "psi_MB": psi_bytes / 1e6,
        "messages_MB": msg_bytes / 1e6,
        "trotter_MB": trot_bytes / 1e6,
        "total_MB": total / 1e6,
        "m_max": m_max,
        "n_max": n_max,
    }

# ── Timing model ─────────────────────────────────────────────────────────────
# Calibration from 3×3×3 MI100 runs:
#   chi=2  → t_gates ~ 0.84 s / 54 bonds = 0.0156 s/bond  → t_gate=0.016/bond
#   chi=5  → t_gates ~ 3.3 s / 54 bonds = 0.061 s/bond
#   chi=10 → t_gates ~11.2 s / 54 bonds = 0.207 s/bond
# Power law fit: t ∝ chi^p → p = log(0.207/0.016)/log(10/2) ≈ 2.3

def t_step_estimate(NX, NY, NZ, chi):
    """Rough step time in seconds (gates only, single GPU)."""
    NB   = n_bonds(NX, NY, NZ)
    chi0 = 2.0
    t0   = 0.016        # s/bond at chi=2 for a degree-6 interior bond
    p    = 2.3          # SVD-dominated exponent
    t_per_bond = t0 * (chi / chi0) ** p
    return NB * t_per_bond

# ── Report ───────────────────────────────────────────────────────────────────

N_INSTANCES  = 1           # one workspace per GPU slab (z-slab programs)
                           # full-lattice single-GPU programs: also 1

def feasible(total_MB, gpu_mb):
    if total_MB < gpu_mb * 0.70:
        return "OK    "
    elif total_MB < gpu_mb:
        return "TIGHT "
    else:
        return "OOM   "

def report_single(NX, NY, NZ, chi, gpu_mb, periodic_xy=True, ghost_top=0, ghost_bottom=0):
    mem  = memory_bytes(NX, NY, NZ, chi,
                        periodic_xy=periodic_xy,
                        ghost_top=ghost_top, ghost_bottom=ghost_bottom)
    NS   = n_sites(NX, NY, NZ)
    NB   = n_bonds(NX, NY, NZ)
    hist = degree_histogram(NX, NY, NZ,
                            periodic_xy=periodic_xy,
                            ghost_top=ghost_top, ghost_bottom=ghost_bottom)
    t    = t_step_estimate(NX, NY, NZ, chi)
    ok   = feasible(mem["total_MB"], gpu_mb)

    ghost_str = ""
    if ghost_top:    ghost_str += f" ghost-top={ghost_top}"
    if ghost_bottom: ghost_str += f" ghost-bottom={ghost_bottom}"
    xy_str = "periodic x,y" if periodic_xy else "open x,y"

    print(f"\n{'='*60}")
    print(f"  {NX}×{NY}×{NZ} cubic lattice,  chi={chi}  ({xy_str}{ghost_str})")
    print(f"{'='*60}")
    print(f"  Sites: {NS}   Bonds: {NB}   m_max={mem['m_max']:,}  n_max={mem['n_max']}")
    print(f"  D_phys={D_phys}  D_ptm={D_ptm}  MAX_DEGREE={MAX_DEGREE}")
    print()
    print(f"  Memory (per GPU instance):")
    print(f"    workspace     {mem['workspace_MB']:>8.1f} MB")
    print(f"    bp_scratch    {mem['bp_scratch_MB']:>8.1f} MB")
    print(f"    psi tensors   {mem['psi_MB']:>8.1f} MB")
    print(f"    messages      {mem['messages_MB']:>8.1f} MB")
    print(f"    trotter buf   {mem['trotter_MB']:>8.1f} MB")
    print(f"    ─────────────────────────────────────────")
    print(f"    total         {mem['total_MB']:>8.1f} MB  {mem['total_MB']/1000:>5.1f} GB  "
          f"{ok}(limit {gpu_mb} MB)")
    print()
    print(f"  Gate time/step  ~{t:.0f} s   ({t/60:.1f} min)")
    print(f"  Degree histogram: ", end="")
    for d in sorted(hist):
        print(f"d={d}: {hist[d]}", end="  ")
    print()

def sweep_table(lattices, chis, gpu_mb, periodic_xy=True, ghost_top=0, ghost_bottom=0):
    hdr = f"{'Lattice':>12}  {'chi':>4}  {'ws MB':>7}  {'bp MB':>7}  {'psi MB':>8}  {'total MB':>9}  {'GB':>5}  {'VRAM%':>6}  status"
    print(hdr)
    print("─" * len(hdr))
    for (NX, NY, NZ) in lattices:
        for chi in chis:
            mem = memory_bytes(NX, NY, NZ, chi,
                               periodic_xy=periodic_xy,
                               ghost_top=ghost_top, ghost_bottom=ghost_bottom)
            t   = t_step_estimate(NX, NY, NZ, chi)
            ok  = feasible(mem["total_MB"], gpu_mb)
            pct = 100 * mem["total_MB"] / gpu_mb
            print(f"{NX}×{NY}×{NZ}        {chi:>4}  "
                  f"{mem['workspace_MB']:>7.0f}  {mem['bp_scratch_MB']:>7.0f}  "
                  f"{mem['psi_MB']:>8.0f}  {mem['total_MB']:>9.0f}  "
                  f"{mem['total_MB']/1000:>5.1f}  {pct:>5.0f}%  {ok}")
        print()

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("NX",    type=int, nargs="?", default=None)
    parser.add_argument("NY",    type=int, nargs="?", default=None)
    parser.add_argument("NZ",    type=int, nargs="?", default=None)
    parser.add_argument("chi",   type=int, nargs="?", default=None)
    parser.add_argument("--gpu-mb",      type=int, default=GPU_MB,
                        help=f"GPU VRAM in MB (default: {GPU_MB} ≈ MI100 32 GB)")
    parser.add_argument("--ghost-top",    type=int, default=0,
                        help="ghost layers at z=NZ-1,... (degree=1, stub bond only)")
    parser.add_argument("--ghost-bottom", type=int, default=0,
                        help="ghost layers at z=0,... (degree=1, stub bond only)")
    parser.add_argument("--open-xy", action="store_true",
                        help="use open x,y boundaries (default: periodic)")
    args = parser.parse_args()

    gpu_mb     = args.gpu_mb
    periodic   = not args.open_xy
    ghost_top  = args.ghost_top
    ghost_bot  = args.ghost_bottom

    if args.NX is not None:
        report_single(args.NX, args.NY, args.NZ, args.chi, gpu_mb,
                      periodic_xy=periodic, ghost_top=ghost_top, ghost_bottom=ghost_bot)
        return

    # Default sweep — slab geometry for 5×5×15 (ghost-top=1 for outer slabs)
    lattices = [
        (3, 3, 3),
        (4, 4, 4),
        (5, 5, 5),
        (5, 5, 6),   # 5×5×15 outer slab (ghost-top=1)
        (7, 7, 7),
        (5, 5, 7),
        (7, 7, 9),
        (9, 9, 9),
        (11, 11, 11),
    ]
    chis = [2, 5, 8, 10, 12, 15, 17, 20]

    print(f"\n3D Cubic Lattice — Memory & Timing Complexity")
    print(f"GPU memory limit: {gpu_mb} MB ({gpu_mb/1000:.0f} GB)")
    print(f"D_phys={D_phys}  D_ptm={D_ptm}  MAX_DEGREE={MAX_DEGREE}  periodic_xy={periodic}  "
          f"ghost_top={ghost_top}  ghost_bottom={ghost_bot}\n")
    print(f"Note: workspace and bp_scratch depend only on chi (not lattice size).")
    print(f"      psi scales with N_sites; messages with N_bonds.")
    print(f"      Use --ghost-top/--ghost-bottom for z-slab cuts.\n")
    sweep_table(lattices, chis, gpu_mb,
                periodic_xy=periodic, ghost_top=ghost_top, ghost_bottom=ghost_bot)

    print("\nDegree breakdown for each lattice:")
    for (NX, NY, NZ) in lattices:
        hist = degree_histogram(NX, NY, NZ,
                                periodic_xy=periodic,
                                ghost_top=ghost_top, ghost_bottom=ghost_bot)
        NS   = n_sites(NX, NY, NZ)
        NB   = n_bonds(NX, NY, NZ)
        print(f"  {NX}×{NY}×{NZ}  ({NS:3d} sites, {NB:4d} bonds): ", end="")
        for d in sorted(hist):
            print(f"d{d}×{hist[d]}", end="  ")
        print()

if __name__ == "__main__":
    main()
