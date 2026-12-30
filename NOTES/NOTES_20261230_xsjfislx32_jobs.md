# Job ticket for xsjfislx32 — 2026-12-30

*Written by the Node-1 Claude session for the xsjfislx32 Claude session.*
*Pull this file, follow the steps, commit logs and a result note back to main.*

---

## Context

We are building the 3D cubic paper. The key experiment is a **χ-sweep on 5×5×15**:
run the same geometry at χ = 10, 12, 14, 17 and measure C(t) + n(v,t) for each χ.
Node 1 (this machine) has already run χ=17 (log: `logs/zslab_5x5x15_k3_chi17_c188.log`).

Your job: run **χ=10** and **χ=12** on 5×5×15, 15 steps, center=188, NV_KEEP=1.
If time allows, also run χ=14.

---

## Setup

```bash
# 1. Pull latest main
cd /scratch/MPF/CppSim
git pull

# 2. Activate Python venv (for the generator)
source /scratch/.venv/bin/activate

# 3. Enter Docker (adjust container name if different from Node 1)
docker exec <your_container_name> bash
# inside docker:
cd /scratch/MPF/CppSim
```

---

## Build

The source `examples/main_zslab_cubic5x5x15_k3_c5_9.cpp` is already committed (cuts 5,9 —
both odd, as the generator requires; cut plane 10 is even and would be rejected).
The Makefile entry may not exist yet; re-run the generator to register it, then compile:

```bash
python3 scripts/gen_cubic_split.py --nx 5 --ny 5 --nz 15 --cuts 5,9
make PHYS_DIM=4 main_zslab_cubic5x5x15_k3_c5_9
```

The generator will keep the existing `.cpp` (already committed) and only add the Makefile
target if missing.

---

## Run

```bash
# χ=10
NV_KEEP=1 ./main_zslab_cubic5x5x15_k3_c5_9 10 15 1e-10 \
    --center=188 --cards=0,1,2 \
    > logs/zslab_5x5x15_k3_chi10_c188.log 2>&1

# χ=12
NV_KEEP=1 ./main_zslab_cubic5x5x15_k3_c5_9 12 15 1e-10 \
    --center=188 --cards=0,1,2 \
    > logs/zslab_5x5x15_k3_chi12_c188.log 2>&1

# χ=14  (run if time allows — lower priority)
NV_KEEP=1 ./main_zslab_cubic5x5x15_k3_c5_9 14 15 1e-10 \
    --center=188 --cards=0,1,2 \
    > logs/zslab_5x5x15_k3_chi14_c188.log 2>&1
```

**Tolerance note**: use `1e-10` (tight) so χ saturates fully at every step.
Center 188 is the bulk center of 5×5×15 (0-indexed, z-slice 7 of 15, site (2,2,7)).

---

## Correctness check

After each run, verify C(1) ≈ −0.896086 (exact anchor for bulk 6-bond site in this model).
The 3-GPU run reports −0.895583 (0.06% step-1 ct_bp artifact — documented, not a bug).
Values outside ±1% of −0.896086 indicate a problem; stop and investigate.

Extract C(t) quickly:
```bash
grep "^C_NL" logs/zslab_5x5x15_k3_chi10_c188.log | head -5
```

---

## Commit back

```bash
# From inside docker (adjust email if needed):
git add -f logs/zslab_5x5x15_k3_chi10_c188.log
git add -f logs/zslab_5x5x15_k3_chi12_c188.log
# (and chi14 if done)

git -c user.name=paolod -c user.email=paolod@amd.com commit -m \
    "Add 3D chi-sweep logs: chi=10,12 on 5x5x15 from xsjfislx32

Co-Authored-By: Claude <noreply@anthropic.com>"

# Push from host (SSH key is on the host):
# exit docker, then:
git push
```

---

## Write a result note

After running, write a brief note:
`NOTES/NOTES_20261230_xsjfislx32_results.md`

Include:
- C(t) table (steps 1–15) for each χ
- Timing per step (from TIME lines in the log)
- CHISTAT lines (min/mean/max χ per step — does it saturate?)
- Any anomalies

Commit and push this note alongside the logs.

---

## What Node 1 will do with these logs

Once your logs are on main, the Node-1 session will:
1. Pull and run `scripts/cubic_nvt_compare.py` across all χ values
2. Apply the χ→χ' distance analysis from the distances paper
3. Generate the chi-convergence figure for the 3D paper

---

## Model reference

Gate: U_b = exp[i(Jε/2)(XX+YY)] · exp[i(J/2)ZZ], kick Rx(0.9π), ε=0.1
3D cubic simple cubic lattice, degree-6 sites.
Exact C(1) = −0.896086 for any bulk site.
