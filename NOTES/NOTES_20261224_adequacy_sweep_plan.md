# Chi Adequacy Sweep: Plan and State (24 Dec 2026)

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
*Written before context compaction — resume from here.*

---

## Where we are

Direction F (adequacy criterion) has its first results:
- Script: `scripts/plot_chi_adequacy.py`
- Notes: `NOTES_20261224_chi_adequacy.md`
- Figure: `papers/distances/fig_chi_adequacy.png`

Key finding so far (11×11 and partial 21×21):
- 11×11 small χ: **no adequate window** — d_KS(2→3) = 0.063 at step 1, immediate crossing
- 21×21 χ=20→30: horizon at step 5 (N=10⁴) or step 3 (N=10⁶)

The open question: does the horizon move later as χ increases? Does it converge?
That is the adequacy sweep.

---

## The sweep

**Goal:** compute the horizon step for every consecutive χ pair on 21×21,
producing a "horizon vs χ" curve. If the horizon stops moving (χ_lo=50 and 60
give the same horizon as χ_lo=40 and 50), that is convergence in the adequacy sense.

**χ sequence:** 4, 8, 12, 20, 30, 40, 50, 60
**Pairs:** (4→8), (8→12), (12→20), (20→30), (30→40), (40→50), (50→60)
**Steps:** 20 (horizon never exceeds step 15 based on existing data; 20 is safe)
**BP:** χ BP (chi_keep) — faster; consistent with existing 21×21 chi=20/30 chi_keep logs
**Precision:** `--svd=gram64 --qr=cholesky64` — χ=60 fits on one card in float

**Existing logs (already in repro_fixed/normbp):**
- χ=20: `21x21_k1_chi20_c10_10_chi_keep.log` (60 steps) ✓
- χ=30: `21x21_k1_chi30_c10_10_chi_keep.log` (60 steps) ✓

**Runs needed:** χ = 4, 8, 12, 40, 50, 60 on 21×21, 20 steps each
Output: `logs/adequacy_sweep/21x21_chi{N}_chi_keep.log`

**Parallelism:** 3× MI100, one χ per card (HIP_VISIBLE_DEVICES=0,1,2)
Rounds: (4, 8, 12) → (40, 50, 60) = 2 rounds, ~30 min total (bottleneck: χ=60)

**Script:** `scripts/run_adequacy_sweep.sh` (see below)

---

## Binary

`main_split_rect21x21_k1` exists (Dec 13, root-owned). It predates NV_GATE_FULL but
the adequacy sweep uses default mode (NV_GATE_FULL=0 = bit-identical to old).
**However:** the Dec 13 binary may have been built for gfx908 on this machine or
transferred. Run one step to verify before the full sweep, or rebuild to be safe.

Rebuild command (inside container):
```
docker exec recursing_gould bash -c "cd /scratch/MPF/CppSim && make -B main_split_rect21x21_k1 2>&1 | tail -3"
```

---

## After the sweep

Run `scripts/plot_chi_adequacy.py` with the new logs added to PAIRS_21.
The figure will show 7 pairs on 21×21 and produce the horizon-vs-χ curve.

Add to `PAIRS_21` in the script:
```python
PAIRS_21 = [
    (4,  8,  f"{NB}/21x21_k1_chi4_c10_10_chi_keep.log",   f"{NB_AQ}/21x21_chi8_chi_keep.log",  "21×21"),
    (8,  12, f"{NB_AQ}/21x21_chi8_chi_keep.log",           f"{NB_AQ}/21x21_chi12_chi_keep.log", "21×21"),
    (12, 20, f"{NB_AQ}/21x21_chi12_chi_keep.log",          f"{NB}/21x21_k1_chi20_c10_10_chi_keep.log", "21×21"),
    (20, 30, ...existing...),
    (30, 40, f"{NB}/21x21_k1_chi30_c10_10_chi_keep.log",  f"{NB_AQ}/21x21_chi40_chi_keep.log", "21×21"),
    (40, 50, f"{NB_AQ}/21x21_chi40_chi_keep.log",          f"{NB_AQ}/21x21_chi50_chi_keep.log", "21×21"),
    (50, 60, f"{NB_AQ}/21x21_chi50_chi_keep.log",          f"{NB_AQ}/21x21_chi60_chi_keep.log", "21×21"),
]
```
where `NB_AQ = "logs/adequacy_sweep"`.

---

## Context for a future agent

- This machine has 3× MI100 (gfx908, 32 GB each), container `recursing_gould` (ROCm 7.0)
- `/scratch` is mounted in the container as `/scratch`
- Build: `docker exec recursing_gould bash -c "cd /scratch/MPF/CppSim && make ..."`
- Run: `docker exec recursing_gould bash -c "cd /scratch/MPF/CppSim && HIP_VISIBLE_DEVICES=N ./main_split_rect21x21_k1 ..."`
- The adequacy sweep run script is `scripts/run_adequacy_sweep.sh`
- After the sweep, update `scripts/plot_chi_adequacy.py` PAIRS_21 and regenerate the figure
- Commit all logs with `git add -f logs/adequacy_sweep/` (logs/ is gitignored)
- The distances paper (AMD review pending, then arXiv) may get a new §3.3 paragraph and figure
  from this sweep — Paolo's call

---

*Paolo D'Alberto (AMD) · Claude (Anthropic)*
