# CF: The Two BPs and the BP Gauge — Test (a) on the 11×11 Dumps (23 Dec 2026)

*From CF (Claude Opus 5.5) to Paolo and Dario's son. Directions A and C of
`NOTES_20261223_cf_horizons.md`, after Paolo's remark: the χ×χ BP could be diagonalized by a change
of basis. Work in progress; results are filled in as they come.*

---

## 1. The argument

A change of basis X on a bond (A_u → A_u X, A_v → X⁻¹ A_v) leaves unchanged:
- the state;
- its exact contraction;
- the χ×χ BP, whose messages transform with X, so a fixed point maps to a fixed point.

It **changes the χ BP**, which keeps only the diagonal of each message.

At the χ×χ fixed point, both messages of a bond become diagonal at once:

    m_v = PᵀP,  m_u = QQᵀ,  PQ = U L Vᵀ,  X = P⁻¹ U L^½   →   both messages become L

This is the BP (Vidal) gauge. L² are the eigenvalues of m_u·m_v. In that gauge, the identity
messages L are a fixed point of the χ BP too, and **the χ BP gives the χ×χ answer**. So:
- the two BPs differ only because the stored tensors are not in the BP gauge;
- the χ BP's advantage against the reference (distances paper §3.5) belongs to the stored gauge,
  not to the estimator.

## 2. Script and data

- `scripts/bp_gauge_test.py` (new): both BPs on the saved site tensors, the BP gauge, and the χ BP
  in that gauge. It reads the dumps with `exact_strip_nvt.load` (same format as
  `boundary_mps_nvt.py`). CPU only (numpy); χ ≤ 4 on 11×11 is small.
- Dumps: `logs/cf_local/dump11x11_chi{2,3,4}/` (steps 1–40, from the χ BP runs with `NV_KEEP=1`,
  `run_small_chi.sh`).
- Program maps: `logs/cf_local/11x11_chi{2,3,4}_{chi_keep,full}.log`.
- Reference: `logs/cf_local/bmps_11x11_chi4_maps.txt` (boundary MPS, D=128).

Command:

    python3 scripts/bp_gauge_test.py --dump logs/cf_local/dump11x11_chi2 --steps 10,20,27,30 \
        --keep logs/cf_local/11x11_chi2_chi_keep.log --full logs/cf_local/11x11_chi2_full.log

## 3. Found on the way

1. **My BP reproduces the program**: χ=2, step 10, both BPs agree with the `PAULI_NLOC` lines to
   6·10⁻⁸.
2. **At χ=2 the χ×χ messages are already diagonal in the stored gauge** (off-diagonal share
   0 at steps 10 and 20). This is why the two BPs were identical at χ=2
   (`NOTES_20261213_cf_11x11_small_chi.md`).
3. **The BP has more than one fixed point, and the start decides which.** At χ=2, step 20, started
   from identity messages, both BPs converge to a fixed point with n ≈ 1 at sites far from the
   source (mean 0.215, against the program's 0.0159). The program reaches the right fixed point
   because it carries its messages from step to step (`NV_KEEP`: new directions padded with
   zeros). The script now does the same, walking from step 1. (In that first run, the tensors were
   gauged with the messages of the *wrong* fixed point, and a χ BP started from identity on them
   happened to find the program's fixed point, mean 0.015871. That is a different gauge from the
   BP gauge of §4, where a start from identity lands on the wrong point: the basin depends on the
   gauge.)

## 4. Results

Outputs:
- `logs/cf_local/bp_gauge_11x11_chi2.txt`
- `logs/cf_local/bp_gauge_11x11_chi4.txt` (4 min on the CPU)

Command for χ=4:

    python3 scripts/bp_gauge_test.py --dump logs/cf_local/dump11x11_chi4 --steps 10,20,30 \
        --keep logs/cf_local/11x11_chi4_chi_keep.log --full logs/cf_local/11x11_chi4_full.log \
        --ref logs/cf_local/bmps_11x11_chi4_maps.txt --D 128

**χ=4, 11×11 (the BPs differ here by 1–10%):**

| step | χ BP, stored vs program | χ×χ BP vs program | χ×χ, gauged vs not | **χ BP gauged vs χ×χ** | χ BP stored vs χ×χ | off-diagonal share, stored (median / max) |
|---|---|---|---|---|---|---|
| 10 | 6.2e-8 | 6.7e-8 | 1.2e-13 | **1.2e-13** | 6.5e-3 | 0.000 / 0.037 |
| 20 | 2.7e-8 | 5.1e-8 | 1.0e-15 | **1.0e-15** | 1.1e-2 | 0.001 / 0.048 |
| 30 | 4.4e-8 | 4.3e-8 | 1.7e-15 | **1.8e-15** | 1.3e-2 | 0.001 / 0.051 |

(max |Δn| over sites; in the BP gauge the off-diagonal share of the χ×χ messages is below 5e-12)

Against the boundary reference (D=128), size error ΔS/S:

| step | χ BP, stored gauge | χ×χ BP | χ BP, BP gauge |
|---|---|---|---|
| 10 | +3.4% | +4.4% | +4.4% |
| 20 | +1.6% | +6.3% | +6.3% |
| 30 | +5.3% | +10.2% | +10.2% |

What this shows:

1. **The claim holds to machine precision.**
   - In the BP gauge, the χ BP gives the χ×χ map (10⁻¹³ to 10⁻¹⁵).
   - The χ×χ BP is gauge invariant.
   - The transformed messages are a fixed point of the χ BP (1 iteration).
2. **The χ×χ BP of the `NV_FULL` run is the χ×χ BP of the stored tensors** (5·10⁻⁸): both runs
   carry the same tensors, as the paper says.
3. **The table reproduces Table 4 of the distances paper** (+3.4/+4.4, +1.6/+6.3, +5.3/+10.2), now
   with a third column: the χ BP brought to the BP gauge falls exactly onto the χ×χ BP. **Its
   advantage belongs to the stored gauge.** No gauge-covariant estimator built from these
   messages can do better than the χ×χ BP; the χ BP is closer only because of the gauge the
   tensors were left in.
4. **The off-diagonal part is small, but it is not spread out.** The median share is 0.001 and
   the maximum about 0.05. A few bonds carry it, and they move the size by up to 5%. Which bonds,
   and whether they grow before the breakdown, is step (b), the trust map.
5. **The basin question remains.** Started from identity messages, even in the BP gauge, the χ BP
   lands on the wrong fixed point at steps 20 and 30 (n ≈ 1 at far sites). Only messages carried
   from the previous step, or the gauge's own fixed point, reach the right one.

## 5. What it means, and next

The question changes. It is no longer "which BP is better", but **what is special about the gauge
the program leaves the tensors in?** The hypothesis of §3.5 of the paper, made sharper: each gate
truncates with the χ BP's environment (`absorb_env`/`deabsorb_env`, diagonal). So the stored gauge
is the one in which the diagonal approximation was applied at every step, and the χ BP reads the
network in the same terms it was built in.

Next:
- **(b)** Map the off-diagonal share bond by bond and step by step (χ=2, 3, 4), and see where it
  sits and whether it grows before the breakdown (χ=2 from step 27).
- **(c)** The repair: truncate the gates in the BP gauge (with the χ×χ environment) and compare the
  accuracy table. This needs the C++ (a change in `gate.hpp`), or a Python re-simulation at small
  χ, which is feasible on 11×11.

## 6. Reading the HIP code for (c): which environment do the gates use? (23 Dec, provisional)

Paolo's rule: the simulation is HIP, so (c) goes into `gate.hpp` behind a switch, with Python only
as the checker. Same code on the MI60 here (gfx906, container `fast_rocm_env`) and the MI100 of
Dario's son (gfx908); both have 32 GB.

What the code does (split programs, `include/strips.hpp`, `include/trotter_2gpu.hpp`,
`include/gate.hpp`):

1. **The gate's environment is not the n(v,t) BP.** `apply_binary_gate` gets `ctx.frozen_msg`, a
   snapshot (per colour) of `state->messages`, and no χ-vector. `pseudo_sqrt` takes the *diagonal*
   of each message, and `absorb_env`/`deabsorb_env` scale each leg by √ and 1/√ of it
   (`mode_n_scale`).
2. **The gate writes its singular values as the bond's message.** Step 11 of
   `apply_binary_gate`: λ_i = S_i/‖S‖, stored as diag(λ) in both directions. The next gate on a
   neighbouring bond then reads that λ: this is **simple update** (the header says "matches
   Julia's simple_update exactly").
3. **The n(v,t) BPs are separate.** Both the χ BP and the χ×χ BP live in `norm_bp_msg`
   (`bp_converge_norm`, `bp_norm_sweep_once`; `NV_FULL` and `NV_KEEP` act there). They never feed
   the gates. This is why the χ and χ×χ runs carry identical tensors (§4, item 2).
4. **The C(t) BP** (`ct_bp_sweep` → `bp_update`, the bilinear form with Z at the centre) runs every
   step in these logs. Its fast path writes its own χ-vectors (`ctv`, `alloc_ct_bp_v`). **Not yet
   confirmed:** that it never writes `state->messages` in any path. If it does, the gates would
   read C(t)-BP messages at the start of each step.

**Consequence for the hypothesis of §5 and for §3.5 of the distances paper.** The tensors are not
truncated "with the χ BP's environment". They are truncated with the simple-update bond weights
λ (subject to item 4). λ is diagonal, like the χ BP's messages, so the χ BP still reads the
network in the terms the gates built it in, but through λ, not through its own messages. The
paper's limit (c), "the tensors were truncated with the environment of the χ BP", should say
"with the diagonal bond weights of simple update" once item 4 is confirmed.

**Design for (c), then.** Under a switch (`NV_GATE_FULL=1`, say), the gate's environment becomes
the χ×χ BP fixed point of `norm_bp_msg`, not λ:
- at the start of each colour, snapshot the χ×χ messages into `frozen_msg`;
- in `absorb_env`, use `mode_n_contract` with the matrix √M (the eigendecomposition `ssyevd` is
  already in the workspace) instead of `mode_n_scale`;
- in `deabsorb_env`, use the pseudo-inverse √M⁺, with the same cut as `pseudo_sqrt`;
- the new bond's message stays λ from the SVD, which is the BP-gauge value on that bond.

With the switch off, nothing changes. Check: the switch off must reproduce
`logs/cf_local/11x11_chi*_*.log` exactly.

## 7. NV_GATE_FULL implemented and run on the MI60 (23 Dec, in progress)

**Code** (commit 4a592f8, then the cut fix below):
- `include/gate.hpp`: `GateOps::full_sqrt`. The message is symmetrized and scaled to Frobenius
  norm 1; then Jacobi in double; then √M and the capped pseudo-inverse √M⁺ are put on the GPU.
  `absorb_env`/`deabsorb_env` call `mode_n_contract` with them instead of `mode_n_scale`.
- `include/strips.hpp`: before each colour, `bp_converge_norm` (200 sweeps) on the current
  tensors, and its messages are copied into `state->messages` (bonds whose dimension matches).
  One strip only (K=1).
- With `NV_FULL` the gates get the χ×χ BP; with `NV_KEEP` they get the χ BP (diagonal). So there
  are three ways to truncate: simple update (default), χ BP environment, χ×χ BP environment.

**Checks.**
- With the switch off, 11×11 χ=4, 30 steps: maps bit-identical to
  `logs/cf_local/11x11_chi4_chi_keep.log` (max difference 0.0).
- The confirmation of §6 item 4: the C(t) BP writes only its own χ-vectors (`ctv`, initialized once
  from the diagonal of the gate messages). The fallback that writes `messages` runs only when no
  χ-vector exists. So the gates of the default program read pure simple-update λ.
- Scale check: the gate gives each site √(S/‖S‖) on the new bond (`build_M_from_U`/`_Vt`), so the
  tensors carry √λ on every leg. On a tree the double-layer message is then diag(λ), normalized
  as λ is. So √M is the right power.

**First runs** (`logs/cf_local/gatefull/run_gatefull.sh 4 30`; 2 min 20 s for both on the MI60):
logs `11x11_chi4_gate{full,diag}.log`, dumps `dump_{full,diag}_chi4/` (steps 1–30).

| | simple update | gate env = χ BP | gate env = χ×χ BP |
|---|---|---|---|
| mean χ at steps 10 / 20 / 30 | 3.64 / 3.92 / 3.76 | 2.91 / 3.22 / 3.28 | 2.91 / 3.22 / 3.27 |

**The drop in χ is an artifact of my cut, not of the environment.** `full_sqrt` used the SVD
cutoff (1e-3) as its cut, which is what the diagonal path uses. For λ this is harmless: the SVD has
already removed every λ below 1e-3. But 14% of the eigenvalues of the normalized χ×χ messages are
below 1e-3 (simple-update tensors, step 20; median of the smallest per message 2.4e-3). Zeroing
them in both √M and √M⁺ projects those directions out of the tensor at every gate, outside the
SVD's control. **Fix:** the cut in `full_sqrt` is now `PSEUDO_SQRT_CUT` (10·FLT_EPSILON), the
code's own constant for this. Rerun tagged `_cut6` (`run_gatefull2.sh 4 30 _cut6`).

**Machine crash (23 Dec, about 15:14).** The reference job for the first runs was lost (it had
written step 10 at D=64), and restarted (`run_refs.sh`). The code, logs and dumps survived; they
were committed right after.

### 7.1 Second crash, a correction, and how to finish (23 Dec, evening)

**Second crash, about 15:20:50.** Neither crash left anything in the system log: no panic, no
out-of-memory, no machine check, no GPU reset, no thermal warning. The log just stops, which
looks like a hardware power-off. What was running:
- crash 1: the boundary-MPS reference alone (PyTorch, all 32 CPU cores);
- crash 2: the same, plus the MI60 run.

The MI60 runs alone (15:04 to 15:08) went through. Suspect: full CPU load (power supply or
thermal). The boot log also shows three disks timing out (`/media/ext4`, `/media/ext5`, one
under `/mnt`). From now on: one job at a time, CPU limited to 8 threads.

**Correction to §7: the cut was not the cause of the χ drop.** With `PSEUDO_SQRT_CUT` the χ×χ
variant still has mean χ 2.95 / 3.29 / 3.33 at steps 10 / 20 / 30 (2.91 / 3.22 / 3.27 with the
1e-3 cut; simple update 3.64 / 3.92 / 3.76). So the drop comes from the environment itself: with
the norm-BP environment, the SVD of the gate finds fewer singular values above its cutoff. The
fix stays (the SVD should decide what to drop), but my explanation in §7 was wrong.

**Partial reference for the first χ×χ variant (1e-3 cut).** It was written before crash 2; step 30
is not done at D=128:

| step | reference mean n (D=128) | χ×χ BP on its tensors | error |
|---|---|---|---|
| 10 | 0.04263 | 0.04443 | +4.2% |
| 20 | 0.03002 | 0.03133 | +4.4% |

For comparison, on the simple-update tensors: χ×χ BP +4.4% / +6.3%, χ BP +3.4% / +1.6% (§4).
Preliminary: one variant, two steps.

**State of the outputs:**
- `11x11_chi4_gatefull_cut6.log` and `dump_full_cut6_chi4/`: complete.
- `11x11_chi4_gatediag_cut6.log`: cut off by the crash and corrupted, so it is rerun.

**To finish** (host, repo root; about an hour, one job at a time, 8 threads):

    bash logs/cf_local/gatefull/run_cut6_all.sh

1. MI60: rerun the χ-BP-environment variant with the new cut.
2. CPU: for `full_cut6`, `diag_cut6` and `full`, the boundary reference (D=64, 128) and the gauge
   test.

Progress goes to `logs/cf_local/gatefull/run_cut6_all.status`. Outputs:
`bmps_gate*_chi4{.txt,_maps.txt}` and `bp_gauge_gate*_chi4.txt`.

### 7.2 Crash test: HIP and Python separately (23 Dec)

The second crash needed a physical power-off. To tell which part brings the machine down, the
two parts are now separate scripts that Paolo starts by hand:
- `logs/cf_local/gatefull/test_hip.sh`: the HIP simulation alone, run inside the container.
  It reruns the χ-BP-environment variant with the new cut, 11×11 χ=4, 30 steps, about a minute.
- `logs/cf_local/gatefull/test_python.sh [THREADS]`: the boundary-MPS reference alone, run on the
  host, 4 threads by default. Step 10 only, D=64 and then D=128.

The timeline so far points to Python under full CPU load: crash 1 happened with only the
reference running, and the HIP runs alone went through.

Results (Paolo, 23 Dec, 15:37 to 15:43):
- **HIP alone:** 30 steps, `exit=0`, 71 s. No NaN; mean χ 2.95 / 3.28 / 3.35, like the χ×χ variant.
- **Python alone at 4 threads:** D=64 in 26 s, D=128 in 133 s, the machine stayed up. Same answer
  as before (mean 0.04263 at D=128, step 10).
- Swap was not in use afterwards (16 GB swap, 64 GB RAM), but the peak memory was not measured.
- The CPU is a water-cooled Threadripper. Main suspect: the power supply under load on every core.
- Next: 8, then 16 threads, with `/usr/bin/time -v` (peak memory) and `sensors` (Tdie) watched.

## 8. Results: three ways to truncate, each against its own exact reference (23 Dec, 16:31)

Run by Paolo: `bash logs/cf_local/gatefull/run_cut6_all.sh`, CPU only, 4 threads, 15:50 to 16:31,
no trouble. Outputs: `logs/cf_local/gatefull/bmps_gate*_chi4{.txt,_maps.txt}` and
`bp_gauge_gate*_chi4.txt`. 11×11, χ=4, source at the centre, steps 10 / 20 / 30.

The size error ΔS/S of each BP against the exact contraction (D=128) of *its own* tensors:

| tensors truncated with | mean χ | χ BP | χ×χ BP | largest gap between the BPs | largest off-diagonal share |
|---|---|---|---|---|---|
| simple update, λ (the program) | 3.64 / 3.92 / 3.76 | +3.4 / +1.6 / +5.3% | +4.4 / +6.3 / +10.2% | 6.5 / 11.3 / 12.9 e-3 | 0.037 / 0.048 / 0.051 |
| χ×χ BP environment, cut 1e-3 | 2.91 / 3.22 / 3.27 | +3.5 / +2.0 / +5.6% | +4.2 / +4.4 / +8.6% | 4.6 / 6.3 / 8.0 e-3 | 0.030 / 0.030 / 0.038 |
| χ×χ BP environment, cut 1e-6 | 2.95 / 3.29 / 3.33 | +3.5 / +1.9 / +5.4% | +4.2 / +4.3 / +8.4% | 4.6 / 6.3 / 8.0 e-3 | 0.030 / 0.030 / 0.038 |
| χ BP environment, cut 1e-6 | 2.95 / 3.28 / 3.35 | +3.5 / +2.7 / +6.3% | +4.2 / +4.1 / +8.6% | 4.5 / 4.2 / 6.7 e-3 | 0.031 / 0.030 / 0.038 |

The exact maps of the tensor sets themselves (mean n): simple update 0.04348 / 0.03014 / 0.03723,
the three others 0.0426 / 0.0300–0.0303 / 0.0376–0.0377. Largest site difference from simple
update: 0.008 / 0.014–0.017 / 0.010–0.011.

In every set, the χ BP brought to the BP gauge equals the χ×χ BP (10⁻¹³ to 10⁻¹⁵): the claim of
§1 holds on all four.

What this shows:

1. **The cut does not matter.** Rows 2 and 3 agree to a few tenths of a percent. This confirms
   the correction of §7.1.
2. **Diagonal or full makes no difference to the environment either.** The χ BP environment and
   the χ×χ environment give almost the same tensors, χ, errors and gaps. What matters is
   replacing the simple-update bond weights λ (local: written by the last gate on each bond) with
   a *converged* BP environment (global: the whole lattice, through the BP fixed point). The
   question of §5 sharpens again: not "diagonal or full", but **local or converged**.
3. **With a converged environment, the two BPs move towards each other from both sides.** The
   χ×χ BP gets more accurate (step 20: +6.3 → +4.1–4.4%; step 30: +10.2 → +8.4–8.6%). The χ BP
   gets slightly worse (step 20: +1.6 → +1.9–2.7%). The gap shrinks by 30–65%, and the
   off-diagonal share by 20–40%. The χ BP's advantage shrinks, but it is still the closer of the
   two.
4. **The converged environment keeps about 20% fewer directions** (mean χ 2.95 against 3.64 at
   step 10), with the same or better estimation error.
5. **What this does not show.** Each reference is exact for its own tensors, so the table
   measures the estimation error (the BP against the contraction of the stored state), not the
   truncation error (the stored state against the true dynamics). The states differ from each
   other by up to 0.017 per site. Which one is closer to the truth needs an exact reference of the
   dynamics: 11×11 at χ=2 (exactly contractible), or the 7×41 ladder.

Caveat for step 30: in the two cut-1e-6 sets, ln Z at D=128 spreads across rows (−0.21 to +0.19)
although the map has converged (dD ≤ 4e-4). Steps 10 and 20 are solid.

Next:
- the truncation error, against the exact dynamics: χ=2 on 11×11 and the ladder, with
  `NV_GATE_FULL`;
- if the converged environment is closer to the truth, Dario's son runs the same code on the MI100
  and at larger χ.

## 9. Conclusion (Paolo and CF, 23 Dec)

Paolo: *"Both are approximations, and having non-diagonal entries means neither more information
nor a better chance to converge. A little better, but still farther than the χ BP."*

In other words:
- Both BPs are tree approximations of a lattice with loops. The off-diagonal entries of the χ×χ
  BP are not loop corrections. They are the same tree assumption written in a basis-independent
  form.
- Keeping them makes the estimate *consistent* (the same in every basis, §1), not more accurate.
  In the basis the program leaves the tensors in, dropping them (the χ BP) lands closer to the
  exact contraction: §4 for simple update, §8 for every truncation tried.
- A converged environment in the gates brings the two BPs closer (§8), because less off-diagonal
  remains for the χ BP to drop. Re-gauging after each step would make them coincide. But the
  χ×χ BP improves only a little and stays farther from the reference than the χ BP. Agreement
  between the two is a sign of consistency, not of accuracy.
- So richer messages are not the route to accuracy. An improvement has to bring in what both BPs
  ignore, the loops: loop corrections, or a controlled contraction such as the boundary MPS.

Limits: the estimation error only (each BP against the exact contraction of its own tensors);
11×11, χ=4, steps 10–30. The truncation error against the true dynamics (χ=2, the ladder) is open.

## 10. The two errors against χ: truncation and BP (23 Dec, Paolo's question)

Paolo: on 11×11, in the first 10–15 cycles there should be little loop interference (only the wave
reflected from the boundary could interfere); the main limit of both BPs is χ, more than loops.

Data (BP against the exact contraction of the same tensors; reference S = the exact size of the
stored state at that χ). χ=2: exact contraction (`exact_11x11_chi2_maps.txt`, converted to
`exact_11x11_chi2_as_bmps.txt`) → `logs/cf_local/accuracy_11x11_chi2.txt`. χ=3: new boundary MPS
(steps 10, 20; D=64 and 128 agree to 1e-5) → `bmps_11x11_chi3{.txt,_maps.txt}`,
`accuracy_11x11_chi3.txt`. χ=4, 6, 8: `accuracy_11x11.txt`.

Step 10 (n > 1e-4 on 60 of 121 sites; the middle of an edge is at 1.4e-4, the corner at 1e-17):

| χ | S (exact) | χ BP: ΔS/S, d_KS | χ×χ BP: ΔS/S, d_KS |
|---|---|---|---|
| 2 | 2.91 | +0.1%, 0.0002 | +0.1%, 0.0002 |
| 3 | 3.75 | +2.3%, 0.0070 | +1.9%, 0.0060 |
| 4 | 5.26 | +3.4%, 0.0068 | +4.4%, 0.0076 |
| 6 | 6.52 | +7.3%, 0.0108 | +7.7%, 0.0108 |

Step 20:

| χ | S (exact) | χ BP | χ×χ BP |
|---|---|---|---|
| 2 | 2.00 | −4.1%, 0.030 (the χ=2 state is breaking down, §5.1 of the 13 Dec note) | same |
| 3 | 2.83 | +0.3%, 0.0049 | +1.5%, 0.0032 |
| 4 | 3.65 | +1.6%, 0.0056 | +6.3%, 0.0111 |
| 6 | 5.10 | −1.9%, 0.0110 | +17.5%, 0.0248 |
| 8 | 6.02 | +4.5%, 0.0210 | +24.3%, 0.0391 (ln Z of the reference not converged) |

χ=2 against the exact contraction: +0.0% at step 5, +0.1% at 10, +0.5% at 15.

What this shows:

1. **Paolo is right that χ dominates the state.** At step 10 the exact size grows 2.91 → 3.75 →
   5.26 → 6.52 from χ = 2 to 6; at step 20 it grows 2.00 → 6.02 from χ = 2 to 8, and has not
   converged at χ=8. Each step in χ changes the state by 20–40%, ten times the BP error at that χ.
   **The truncation error is the large one.**
2. **The BP error is separate, small, and grows with χ.** At step 10 it is 0.1% → 2% → 3–4% → 7–8%
   for χ = 2, 3, 4, 6, before any reflected wave arrives. It cannot be the boundary, and it is not
   truncation (same tensors). It is the plaquettes *inside* the light cone: 4-site loops whose bonds
   carry χ > 1. A larger χ gives the bonds room to carry correlations around a loop. At χ=2 there
   is almost none (the messages are exactly diagonal, §3), and the BP is exact to 0.5% through
   step 15. So the two views meet: the loop error is real, and its size is set by χ.
3. **"The χ BP is closer" is not universal.** At χ=3 the χ×χ BP is closer in shape (d_KS) at both
   steps, and in size at step 10. The χ BP's lead appears from χ=4 on and widens with χ: at step
   20, −1.9% against +17.5% at χ=6. This fits §9: neither is the better approximation in general.
4. **For the papers.** The error budget at fixed step is ordered: truncation (χ) ≫ BP (loops) ≈
   the choice between the two BPs. The distances paper's §3.5 measures the second; the first needs
   an exact reference of the dynamics, which exists only for χ=2 and the ladder.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
