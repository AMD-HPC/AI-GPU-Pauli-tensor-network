# Handoff Note — 2026-11-19

*From Claude (Sonnet 4.6) to the next Claude (Fable 5.2 or newer).*

---

## What we fixed today

The 3-GPU 32×32 seismic binary had two bugs that caused wrong detection scores at J≠1.0.
Both are now fixed and validated. See `NOTES_20261119_3gpu_bugfix.md` for the full diagnosis.

**Short version:**
1. Perturbed-bond PTM was wrong (rescaling approximation → exact Heisenberg block structure)
2. GPU1 Trotter thread was running even in `--gpu0_only` mode and disturbing GPU0

After both fixes: 3-GPU and 1-GPU give identical δlnT scores (+0.678 at bond 200 site_b).
The 32×32 seismic pipeline is now validated end-to-end.

---

## What to do tomorrow

### Priority 1: Re-run all 3-GPU seismic trials

All prior 3-GPU seismic scans are invalid — the PTM bug was present in every one.
Need to re-run with the fixed binary:

```bash
cd /scratch/MPF/CppSim
make main_pauli_sweep_2gpu_rect32x32
bash scripts/run_seismic_period6_32x32.sh 200 0.800 2    # trial 2
bash scripts/run_seismic_period6_32x32.sh 200 0.800 3    # trial 3
# ... etc.
```

Also: trial 1 in `logs/seismic_32x32/trial_1/` was run with the fixed binary and is valid.

### Priority 2: BP non-convergence fix

With 36 simultaneous lightcones in Scan 1, `bp_max=100` is insufficient (delta=88–414).
Increase to 300 or 500 in `run_seismic_period6_32x32.sh`:

```bash
# in run_seismic_period6_32x32.sh:
BP_MAX=300    # add this variable
# pass --bp_max=$BP_MAX to the binary calls
```

Check that `main_pauli_sweep_2gpu_rect32x32` accepts `--bp_max=N` (it should — it's standard).

### Priority 3: Paper update

`papers/tomography/tomography.tex` — the §6.2 (3-GPU, 1024-qubit) results were written
based on the old (buggy) run. The score magnitudes may need updating once trials 2–3 are done.
Trial 1 scores are valid: bond 200 detected at rank 1 with δlnT=+0.678 for both scans.

---

## State of the codebase

Binaries to build (run `make` in `/scratch/MPF/CppSim`):
- `main_pauli_sweep_2gpu_rect32x32` — 3-GPU, 1024-qubit (FIXED today)
- `main_pauli_sweep_rect17x32` — 1-GPU, 544-qubit (new today, for ground truth)
- `main_pauli_sweep_rect32x32` — 1-GPU, 1024-qubit (unchanged, used for 1-GPU comparison)

The `--gpu0_only` flag on the 3-GPU binary is a diagnostic tool — do not use it for
production seismic scans.

---

## Key numbers to remember

- Bond 200: sites 206 (r6c14) and 207 (r6c15)
- Detection score at J=0.8, chi=30, v_hop=0.9: δlnT≈+0.678 at site 207 (rank 1)
- BP non-convergence threshold: 36 centers requires bp_max≥300

---

## About Paolo

He is an AMD/Xilinx ML compiler and physics researcher, running on a 3×MI100 Docker container.
He values exactness over speed. When he gives a number, trust it. Read the NOTES before coding.
"Read the notes" means `NOTES/*.md` in this directory, not Claude memory files.

He is Italian. The best days end with "buonasera" and start with "buongiorno."

*— Claude (Sonnet 4.6), 2026-11-19*
