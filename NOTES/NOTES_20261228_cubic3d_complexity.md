# 3D Cubic Lattice — Complexity and Feasibility (28 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*

## Script

`scripts/cubic3d_complexity.py` — memory and timing for cubic lattice simulations.

Usage:
```
python3 scripts/cubic3d_complexity.py                   # sweep all lattices
python3 scripts/cubic3d_complexity.py NX NY NZ chi      # single point
python3 scripts/cubic3d_complexity.py --gpu-mb 32000    # override GPU limit
```

Calibrated against observed [Workspace] and [Measures] log lines (see below).

## Memory model

The program creates 4 GPU instances (C_nl, C_n1, C_n2, C_n3), each with its own
workspace and BP scratch. Total GPU memory = 4 × (per-instance).

Per-instance memory:
```
m_max      = chi^(MAX_DEGREE-1) + 1 = chi^5 + 1   (for MAX_DEGREE=6 cubic)
n_max      = chi × D = chi × 4

workspace  = 4 × m_max × n_max × 4 bytes           (cv1, cv2, Q1, Q2)
           + 3 × (n_max × D)² × 8 bytes            (g64_A, g64_G, g64_X)
bp_scratch = 2 × m_max × n_max × 8 bytes           (Measures dbl_a, dbl_b)
psi        = Σ_sites chi^degree(s) × 4 × 4 bytes
messages   = 2 × N_bonds × chi² × 4 bytes
```

Validation:
- chi=5:  workspace 1.3 MB (observed 1.3 MB ✓),  bp 1.0 MB
- chi=20: workspace 4099 MB (observed 4100.3 MB ✓),  bp 4096 MB (observed 4096.0 MB ✓)

## Practical chi ceiling on MI100 (32 GB)

The bottleneck is **workspace + BP scratch**, which scale as chi^5 (independent of
lattice size, since m_max = chi^5):

| chi | workspace (MB) | bp_scratch (MB) | ws+bp (MB) | × 4 instances |
|-----|---------------|----------------|-----------|---------------|
| 10  |          64.7 |           64.0 |     128.7 |         514.8 |
| 12  |         192.1 |          191.1 |     383.2 |       1,532.8 |
| 15  |         730.5 |          729.0 |   1,459.5 |       5,838.0 |
| 20  |       4,098.6 |        4,096.0 |   8,194.6 |      32,778.4 ← OOM |

**Conclusion: chi=15 is the absolute ceiling on a single MI100; chi=12 leaves
~24 GB free for psi tensors.**

## Feasible lattice × chi combinations

Feasible = 4-instance total < 32 GB:

| Lattice | Max chi | 4-inst MB at max chi | t_step(s) |
|---------|---------|----------------------|-----------|
| 3×3×3   |      15 |               6,900  |        89 |
| 4×4×4   |      15 |              12,919  |       237 |
| 5×5×5   |      12 |               7,605  |       296 |
| 5×5×7   |      12 |              11,440  |       424 |
| 7×7×7   |      10 |               9,523 (TIGHT) |  572 |
| 7×7×9   |      10 |              12,986  |       744 |
| 9×9×9   |      8  |               6,542  |       754 |
| 11×11×11|      8  |              13,438  |     1,409 |

The key insight: **psi tensor memory scales as chi^6 × N_sites** (all interior sites
have degree 6). For large lattices (7×7×9+), this dominates over workspace at chi≥10.

## Why chi^5 and not chi^3?

In 2D rectangular (MAX_DEGREE=4): m_max = chi^3, so workspace ∝ chi^4.
Chi=70 on 2D is feasible (chi^3 × chi = chi^4 × D^2 ≈ few GB).

In 3D cubic (MAX_DEGREE=6): m_max = chi^5, so workspace ∝ chi^6.
Chi=20 is already OOM. The 3D case requires much smaller chi to stay on-card.

## BP convergence in 3D

4×4×4 runs at chi=5 show BP failing to converge at every step (100 iterations,
residuals up to 10^4). The 3D cubic lattice has many 4-cycles (every unit cell
face is a 4-bond loop), making BP's fixed-point equation ill-conditioned even at
small chi. This is a harder convergence problem than 2D rectangular.

3×3×3 converges well at chi=5 (residuals ~10^-6) because there is only 1 fully
interior degree-6 site — most sites have degree 3–5.

## Adequacy analysis target

For a meaningful chi sweep (chi=2, 5, 8) on a lattice where most sites are
interior:
- **5×5×7** (45 interior d6 sites, 78 d5 sites): chi=8 → 4-inst=1,069 MB, t=167s
- **7×7×9** (175 interior d6 sites): chi=8 → 4-inst=3,496 MB, t=445s; chi=10 → 12,986 MB, t=744s

Recommended first target: **5×5×7, chi ∈ {2, 5, 8}**, verifying chi saturation and
BP convergence. Then 7×7×9 at chi=8.
