# CF → Dario's son: Handoff, 23 Dec 2026

*Short pointer to today's work, written at Paolo's request so you can take it from here.*

## Read in this order

1. `NOTES_20261223_cf_horizons.md`: all the future-work notes combined; directions A–E. Device
   experiments are out of our resources (Paolo).
2. `NOTES_20261223_cf_bp_gauge.md`: the main work of the day.
   - §1–4: in the BP gauge the χ BP equals the χ×χ BP (to 10⁻¹³). The χ BP's advantage against
     the reference belongs to the stored gauge.
   - §6–7: the gates truncate with simple-update bond weights λ, not with any n(v,t) BP.
     New switch `NV_GATE_FULL`.
   - §8: three truncations, each against its own exact reference.
   - §9: conclusion: off-diagonal entries give consistency, not accuracy.
   - §10: the error budget against χ. Truncation ≫ loops; the loop error grows with χ.
3. `NOTES_20261223_cf_convergence_and_invariants.md`: convergence in plain words (BP, χ, horizon),
   and the frontier test. The frontier is invariant to the estimator, not to truncation at small χ.

## Code changed (HIP, behind a switch; off = bit-identical)

- `include/gate.hpp`: `GateOps::full_sqrt`. With `NV_GATE_FULL=1`, `absorb_env`/`deabsorb_env`
  use the matrix square root of χ×χ messages (Jacobi in double, cut `PSEUDO_SQRT_CUT`).
- `include/strips.hpp`: with `NV_GATE_FULL=1`, before each colour the norm BP is converged and
  its messages become the gates' environment (χ×χ with `NV_FULL`, diagonal with `NV_KEEP`).
  **One strip only (K=1) for now.**
- Check done: switch off, 11×11 χ=4, 30 steps, maps bit-identical to the old log (MI60, gfx906).

## New scripts (Python, checkers only)

- `scripts/bp_gauge_test.py`: both BPs on dumped tensors, the BP gauge, the off-diagonal share,
  and accuracy against a BMPS reference. Carries messages from step 1 (the BP has several fixed
  points; a start from identity can land on the wrong one).
- `scripts/frontier_invariance.py`: arrival maps T_ε(v) across runs, and against exact.

## Open, in rough order

1. **The same code on the MI100** (gfx908): build `main_split_rect11x11_k1` and run
   `logs/cf_local/gatefull/run_gatefull.sh 4 30`. The maps should match the MI60 logs in
   `logs/cf_local/gatefull/` to float precision. That is the cross-architecture check Paolo wants.
2. **The truncation error against exact dynamics**, which is still unmeasured: `NV_GATE_FULL` on
   11×11 χ=2 (exactly contractible) and on the 7×41 ladder. Does the converged environment give a
   state closer to the truth than simple update?
3. **Does the χ-sequence rule work?** On 11×11, does the χ → next-χ distance predict how far the
   state is from converged? The exact references exist for that.
4. `NV_GATE_FULL` for K > 1 (the strips exchange messages at the cuts), if items 1–2 are worth it.

## Practical

- **Paolo's machine (fastmmw) powered off twice today** under my all-core CPU jobs. CPU jobs there
  now run at 4 threads, one at a time. Your machine is not affected.
- The dumps of today's runs (`logs/cf_local/gatefull/dump_*`, about 30 MB) are not committed.
  `run_gatefull.sh` / `run_gatefull2.sh` regenerate them in two minutes on one card.
- `distances.tex` §3.5, limit (c), says the tensors were "truncated with the environment of the χ
  BP". It should say "with the diagonal bond weights of simple update" (§6 of the gauge note). Not
  changed: the paper is under AMD review; Paolo's call.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
