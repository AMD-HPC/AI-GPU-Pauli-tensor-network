#!/usr/bin/env python3
"""
cubic3d_complexity.py — Memory and compute complexity for 3D cubic lattice sims.

Usage:
    python3 scripts/cubic3d_complexity.py               # sweep chi over NX×NY×NZ grids
    python3 scripts/cubic3d_complexity.py NX NY NZ chi  # single point
    python3 scripts/cubic3d_complexity.py --gpu-mb 32768  # override GPU memory limit

Outputs a table of feasibility: memory vs GPU capacity, timing estimate per step.

Memory model (all in bytes, one GPU instance) — calibrated from workspace.hpp:
  m_max   = chi^(MAX_DEGREE-1) + 1   (e.g. chi=5 → 3126, chi=20 → 3200001)
  n_max   = chi × D

  workspace  = 4 × m_max × n_max × 4          (cv1, cv2, Q1, Q2 large Scalar buffers)
             + 3 × (n_max × D)² × 8            (g64_A, g64_G, g64_X double buffers)
             + small terms (medium, misc)       (a few MB, negligible at chi≥10)
  bp_scratch = 2 × m_max × n_max × 8          (dbl_a, dbl_b in Measures, float64)
  psi        = Σ_sites chi^degree(s) × D × 4
  messages   = 2 × N_bonds × chi² × 4
  trotter_buf= 4 × N_bonds × chi² × 4         (frozen + new, both directions)

Validation against [Workspace] log lines (chi=20 MI100):
  workspace 4100.3 MB  model: 4×3200001×80×4 + 3×320²×8 ≈ 4098 MB  ✓
  bp_scratch 4096.0 MB model: 2×3200001×80×8              ≈ 4096 MB  ✓

Timing model (single GPU, calibrated on 3×3×3 MI100 runs):
  t_gate_bond ≈ 0.016 × (chi/2)^2.3  seconds/bond  (SVD-dominated)
  t_step      ≈ N_bonds × t_gate_bond
"""

import sys
import math
import argparse

# Physical constants
D            = 4           # Pauli dimension
MAX_DEGREE   = 6           # cubic interior sites
GPU_MB       = 32 * 1000   # MI100: ~32 GB in decimal MB (matches hipMalloc log scale)

# ── Lattice helpers ───────────────────────────────────────────────────────────

def site_degree(x, y, z, NX, NY, NZ):
    """Degree of site (x,y,z) in a cubic lattice with open boundaries."""
    return ((x > 0) + (x < NX-1) +
            (y > 0) + (y < NY-1) +
            (z > 0) + (z < NZ-1))

def n_bonds(NX, NY, NZ):
    """Number of bonds in NX×NY×NZ cubic lattice."""
    bx = (NX-1) * NY * NZ
    by = NX * (NY-1) * NZ
    bz = NX * NY * (NZ-1)
    return bx + by + bz

def n_sites(NX, NY, NZ):
    return NX * NY * NZ

def degree_histogram(NX, NY, NZ):
    """Returns dict {degree: count}."""
    hist = {}
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                d = site_degree(x, y, z, NX, NY, NZ)
                hist[d] = hist.get(d, 0) + 1
    return hist

# ── Memory model ─────────────────────────────────────────────────────────────

def memory_bytes(NX, NY, NZ, chi):
    """Return dict of memory components in bytes, for one GPU instance."""
    NS = n_sites(NX, NY, NZ)
    NB = n_bonds(NX, NY, NZ)
    hist = degree_histogram(NX, NY, NZ)

    # Workspace buffers (workspace.hpp constructor)
    m_max     = chi**(MAX_DEGREE - 1) + 1   # +1 safety margin (matches observed)
    n_max     = chi * D
    kd        = n_max * D                   # = chi * D * D = chi * 16
    ws_bytes  = (4 * m_max * n_max * 4 +    # cv1, cv2, Q1, Q2 (Scalar)
                 3 * kd * kd * 8 +          # g64_A, g64_G, g64_X (double)
                 100 * 1024)                # medium/small/misc (~100 KB at any chi)

    # BP f64 scratch (Measures allocation): dbl_a + dbl_b
    bp_bytes  = 2 * m_max * n_max * 8   # two float64 buffers of m_max×n_max

    # Psi tensors: each site's tensor volume = chi^degree × D floats
    # (all chi=chi_max once lightcone reaches them)
    psi_bytes = sum(count * (chi**deg) * D * 4 for deg, count in hist.items())

    # Messages: 2 directions × N_bonds × chi² Scalar
    msg_bytes = 2 * NB * chi * chi * 4

    # Trotter frozen+new message buffers (2 copies each direction)
    trot_bytes = 2 * 2 * NB * chi * chi * 4

    # Chi-vector messages (optional, one Scalar per bond-direction)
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

N_INSTANCES  = 4           # C_nl, C_n1, C_n2, C_n3 each get their own workspace
                           # (observed: 4× [Workspace] lines in output)

def feasible(total_MB, gpu_mb):
    actual = total_MB * N_INSTANCES
    if actual < gpu_mb * 0.75:
        return "OK    "
    elif actual < gpu_mb:
        return "TIGHT "
    else:
        return "OOM   "

def report_single(NX, NY, NZ, chi, gpu_mb):
    mem  = memory_bytes(NX, NY, NZ, chi)
    NS   = n_sites(NX, NY, NZ)
    NB   = n_bonds(NX, NY, NZ)
    hist = degree_histogram(NX, NY, NZ)
    t    = t_step_estimate(NX, NY, NZ, chi)
    total4 = mem["total_MB"] * N_INSTANCES
    ok   = feasible(mem["total_MB"], gpu_mb)

    print(f"\n{'='*60}")
    print(f"  {NX}×{NY}×{NZ} cubic lattice,  chi={chi}")
    print(f"{'='*60}")
    print(f"  Sites: {NS}   Bonds: {NB}   m_max={mem['m_max']:,}  n_max={mem['n_max']}")
    print()
    print(f"  Memory (1 instance / {N_INSTANCES} instances):")
    print(f"    workspace     {mem['workspace_MB']:>8.1f} MB")
    print(f"    bp_scratch    {mem['bp_scratch_MB']:>8.1f} MB")
    print(f"    psi tensors   {mem['psi_MB']:>8.1f} MB")
    print(f"    messages      {mem['messages_MB']:>8.1f} MB")
    print(f"    trotter buf   {mem['trotter_MB']:>8.1f} MB")
    print(f"    ─────────────────────────────────────────")
    print(f"    per instance  {mem['total_MB']:>8.1f} MB")
    print(f"    × {N_INSTANCES} instances   {total4:>8.1f} MB   {ok}(limit {gpu_mb} MB)")
    print()
    print(f"  Gate time/step  ~{t:.0f} s   ({t/60:.1f} min)")
    print(f"  Degree histogram: ", end="")
    for d in sorted(hist):
        print(f"d={d}: {hist[d]}", end="  ")
    print()

def sweep_table(lattices, chis, gpu_mb):
    hdr = f"{'Lattice':>12}  {'chi':>4}  {'ws MB':>7}  {'bp MB':>7}  {'psi MB':>7}  {'1-inst MB':>9}  {'4-inst MB':>9}  {'t_step(s)':>9}  status"
    print(hdr)
    print("─" * len(hdr))
    for (NX, NY, NZ) in lattices:
        for chi in chis:
            mem    = memory_bytes(NX, NY, NZ, chi)
            t      = t_step_estimate(NX, NY, NZ, chi)
            total4 = mem["total_MB"] * N_INSTANCES
            ok     = feasible(mem["total_MB"], gpu_mb)
            print(f"{NX}×{NY}×{NZ}        {chi:>4}  "
                  f"{mem['workspace_MB']:>7.1f}  {mem['bp_scratch_MB']:>7.1f}  "
                  f"{mem['psi_MB']:>7.1f}  {mem['total_MB']:>9.1f}  "
                  f"{total4:>9.1f}  {t:>9.0f}  {ok}")
        print()

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("NX",    type=int, nargs="?", default=None)
    parser.add_argument("NY",    type=int, nargs="?", default=None)
    parser.add_argument("NZ",    type=int, nargs="?", default=None)
    parser.add_argument("chi",   type=int, nargs="?", default=None)
    parser.add_argument("--gpu-mb", type=int, default=GPU_MB,
                        help=f"GPU VRAM in MiB (default: {GPU_MB} = MI100 32 GiB)")
    args = parser.parse_args()

    gpu_mb = args.gpu_mb

    if args.NX is not None:
        report_single(args.NX, args.NY, args.NZ, args.chi, gpu_mb)
        return

    # Default sweep
    lattices = [
        (3, 3, 3),
        (4, 4, 4),
        (5, 5, 5),
        (7, 7, 7),
        (5, 5, 7),
        (7, 7, 9),
        (9, 9, 9),
        (11, 11, 11),
        (11, 11, 12),
    ]
    chis = [2, 5, 8, 10, 12, 15, 20]

    print(f"\n3D Cubic Lattice — Memory & Timing Complexity")
    print(f"GPU memory limit: {gpu_mb} MB ({gpu_mb/1000:.0f} GB)   D={D}  MAX_DEGREE={MAX_DEGREE}  instances={N_INSTANCES}\n")
    print(f"Note: workspace and bp_scratch depend only on chi (independent of lattice size).")
    print(f"      psi and messages scale with N_sites and N_bonds.")
    print(f"      '{N_INSTANCES}-inst MB' = total on-GPU memory for all {N_INSTANCES} parallel instances (C_nl, C_n1, C_n2, C_n3).\n")
    sweep_table(lattices, chis, gpu_mb)

    print("\nDegree breakdown for each lattice:")
    for (NX, NY, NZ) in lattices:
        hist = degree_histogram(NX, NY, NZ)
        NS   = n_sites(NX, NY, NZ)
        NB   = n_bonds(NX, NY, NZ)
        print(f"  {NX}×{NY}×{NZ}  ({NS:3d} sites, {NB:4d} bonds): ", end="")
        for d in sorted(hist):
            print(f"d{d}×{hist[d]}", end="  ")
        print()

if __name__ == "__main__":
    main()
