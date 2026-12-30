# The cubic n(v,t) jump is the 2D squared-network restart, reproduced in 3D (28 Dec 2026)

*Paolo D'Alberto (AMD) - Claude (Anthropic)*

Companion to NOTES_20261228_cubic_zbounce_nvt_cdf.md (the rail that caught it) and the
2D finding nvt_squared_network_finding (12 Dec 2026). Paolo: "it looks like you reproduce
the same problem we had in 2D" - confirmed, same mechanism, nothing 3D-specific.

## What the rail caught

The within-run smoothness rail (scripts/cubic_nvt_compare.py --rail) flagged step 5->6 of the
golden 5x5x9 chi=17 run at +30 sigma. The driver is the total weight / mean Pauli size
S(t)=sum_v n(v,t), which jumps non-physically:

  step 5: 7.94   step 6: 56.77   step 7: 51.26   step 8: 12.22   (should grow smoothly ~9,11,13)

C(t) is unaffected (smooth decay, BP residual ~1e-6) because it uses a different measure.
The 5x5x6 chi=18 run is clean (S grows 1.5->15.9; rail a smooth ~0.03 plateau).

## Which BP, and how it is initialised (read from the code)

The n(v,t) norm BP is set by the default path (the golden runs pass no env flags):

- **BP type:** chi x chi messages updated with the DIAGONAL / squared-network approximation.
  `bp_update_norm` (measures.hpp:1680) uses the full matrix update only if `nv_full()`, which
  is false by default (NV_FULL unset -> from=-1, measures.hpp:1810-1822). So the default is the
  squared network, NOT the full chi x chi matrix BP (NV_FULL=1) and NOT the pure chi-vector
  Vidal BP (messages_v). The messages are stored chi x chi (norm_bp_msg, allocated
  bond.chi*bond.chi at measures.hpp:2055) but updated diagonally.
- **Initialisation on a bond-dimension change:** FROM ZERO. When norm_bp_msg_chi[idx] != bond.chi
  the message is re-initialised to identity diag(1/chi) (measures.hpp:2033-2035,2057) - a cold
  restart, not carried from the previous step. Only NV_FULL / NV_KEEP copy the old oc x oc block
  (measures.hpp:2045-2053); NV_RESET forces the cold behaviour. The in-code comment
  (measures.hpp:2036-2039) already says restarting from the identity "sends the BP to another
  fixed point" on 21x21.

That cold restart on every chi change is the jump.

## Why 5x5x9 and not 5x5x6: geometry-modulated timing

Same bug, different firing time. The restart fires whenever a bond grows chi (a bond enters the
light cone, chi 1 -> larger). 5x5x6 fills by step ~4 (no late chi changes -> smooth). 5x5x9's
z-cone keeps pushing fresh bonds past chi=1 at steps 6-8, so the restarts cluster there and S(t)
spikes. In 2D the wide lattice fills steadily; the cube just concentrates the restarts in z.

## Fix (the 2D fix) - confirmation in flight

Keep the messages across chi changes: NV_KEEP=1 (keep the diagonal messages) or NV_FULL=1
(full matrix from step 1). Reruns of 5x5x9 chi=17 with each are running (logs/golden_1gpu/bpfix/);
expect S(t) to grow smoothly and the rail spikes to vanish, per the 2D result "with messages kept
neither chi BP nor chi x chi BP jumps." RESULTS PENDING - update here when they finish.

Production implication: the cubic n(v,t) should run on the kept-messages path (make it the
default for the cubic programs, matching the strip programs); then the golden 5x5x9 n(v,t) is
clean. C(t) golden is already good for both heights.

## CONFIRMED (NV_KEEP, 28 Dec): the fix works

Rerun of 5x5x9 chi=17 with NV_KEEP=1 (keep the diagonal messages across chi changes, same
squared-network BP otherwise). S(t):

| step | default | NV_KEEP |
|---|---|---|
| 5 | 7.94 | 7.94 |
| 6 | 56.77 | 9.37 |
| 7 | 51.26 | 10.73 |
| 8 | 12.22 | 12.22 |

Steps 1-5 and 8-10 are bit-identical to the default; only the corrupted 6-7 are repaired, and
S(t) now grows smoothly. The rail spikes (0.78) are gone, leaving a ~0.03 plateau; the lone
remaining flag (6->7, +6.7 sigma) is the short-series walk-forward tuning artifact that the clean
5x5x6 run also shows, not the anomaly. So the cold restart from identity was the cause and
keeping the messages removes it - the 2D fix, confirmed in 3D. (NV_FULL=1 full-matrix rerun was
also launched; it is the slower path and expected to be clean too.) Figure:
figs/fig_cubic_rail_bpfix.png (default spiking vs NV_KEEP smooth vs 5x5x6 clean reference).

## KEEP is the reference; chi vs chixchi; golden = the 3-GPU agreement target (28 Dec, with Paolo)

Reference and BP scheme:
- No-restart is the reference requirement for n(v,t): the restart-from-identity is a bug; any
  reference must keep its messages. The default golden n(v,t) is disqualified where restarts
  fire (5x5x9 steps 6-7).
- NV_FULL (chixchi BP) and NV_KEEP (chi, diagonal/squared-network BP) are DIFFERENT BP schemes
  that can converge to DIFFERENT fixed points (known in 2D; the open "quiet ~25% separation").
  The ~1.4% gap here (S step 6: NV_FULL 9.24 vs NV_KEEP 9.37) is that chi-vs-chixchi
  separation, NOT an accuracy ladder - neither is exact. A reference n(v,t) must be LABELLED by
  its scheme: "chi BP, no restart" (NV_KEEP) or "chixchi BP, no restart" (NV_FULL).

Fast vs slow on 1 GPU - the agreement:
- gram64 agrees with gesvd to FP32. Like-for-like (both NV_KEEP): n(v,t) CDF d_KS 2.9e-3 ->
  6e-5 across all 10 steps; C(t) to ~5e-4. The only place fast "disagrees" with the slow
  GOLDEN is n(v,t) steps 6-7 (d_KS 0.77) = the GOLDEN restart bug, not the fast path.
- jacobi SVD hangs at saturated chi (not viable); 2 lanes OOM at the ceiling; NV_FULL ~1920 s/step
  (reference only). Fastest reliable = gram64 + cholesky64 + NV_KEEP, 2.2x, FP32-faithful.

The golden purpose = the 3-GPU agreement target:
- The 1-GPU golden exists so the future 3-GPU z-slab split can be validated: C(t) tightly,
  n(v,t) within a CDF-distance tolerance (BP reconverges across the cut, so not bit-match).
- WHY no-restart is REQUIRED (not just nicer): on 3 GPUs the slab split changes the per-slab chi
  schedule, so restarts would fire at DIFFERENT steps than on 1 GPU -> spurious "disagreement"
  that is pure bug-timing artifact. No-restart -> both smooth -> the comparison measures the
  real question (does the split change the physics).
- Compare scheme-to-scheme: chi-BP 3-GPU vs NV_KEEP golden, chixchi-BP 3-GPU vs NV_FULL golden.

3-GPU needs BOTH BP schemes (Paolo, agreed):
- (1) scheme-matched agreement test (both goldens); (2) the chixchi-vs-chi comparison (to be
  redone in 3D) is exactly what multi-GPU unlocks at the larger volumes where chixchi is
  expensive, so both must run there; (3) they cross the slab cut differently: chi BP exchanges
  the diagonal chi-vector across cut-planes (light); chixchi BP exchanges full chixchi matrices
  and does the full-matrix update from the neighbour slab (heavy).

CORRECTION (Paolo: "the 3GPU 2D already deals with the BP algorithm, read the notes"). The
cross-cut BP is NOT unbuilt - the 2D multi-GPU already does global BP across cuts, and the k-strip
generator generalises it. What exists today (do not re-invent it):
- The measurement BP across the cut is a bidirectional norm_bp_msg exchange with its own
  convergence loop: each domain runs bp_converge_norm locally, then swaps the cut-bond boundary
  messages (GPU1's msg_from_b into GPU0's stub and vice versa) and runs correction sweeps until the
  boundary message change < 1e-4, then compute_pauli_profile(skip_bp_converge). Hooks:
  set_norm_bp_msg / norm_bp_msg_ptr / bp_norm_sweep_once / skip_bp_converge in measures.hpp
  (NOTES_20261124_2gpu_bp_exchange.md). The gate-level frozen BP (Lambda_cut via stubs) is already
  bit-identical to 1-GPU; only the measurement BP needs the cross-domain messages, and it has them.
- This is generalised to k strips / k-1 cuts in include/strips.hpp (split::run_split) via
  scripts/gen_rect_split.py --cuts; k=2 is byte-identical to the old 2-GPU program, a middle strip
  works, and a second cut costs no extra BP rounds (NOTES_20261204_kstrip_results.md). So "global BP
  across the cut" for the diagonal (chi-vector) scheme is BUILT, validated, and runs on 3 cards.
- Known, accepted residual: split-domain normalisation differs from the global domain, giving
  ~15-17% at boundary-adjacent sites; it is systematic and cancels in delta_lnT (the seismic
  ratio). That is the real open edge of the exchange, not the existence of the exchange.

So for the 3-GPU cubic, the chi-BP cross-cut machinery is reuse, not new work. The two genuinely
new pieces are: (a) the cut is now a PLANE (a 2D face of the cube), so the exchange runs over a 2D
sheet of cut bonds instead of a 1D row - same per-bond protocol, more bonds; and (b) the chixchi
full-matrix cross-cut UPDATE - the 2D code already ships norm_bp_msg (chixchi storage) across the
cut, but the heavy full-matrix update from the neighbour slab in the chixchi regime is the new part.
Build the cut-plane exchange to carry EITHER a chi-vector OR a chixchi matrix per cut bond -> both
modes; the chixchi cross-cut update is the ambitious version and its natural home.

Status: NOT locking NV_KEEP as default yet (Paolo: "do not worry, very likely we will redo the
chixchi vs chi comparison"). Golden C(t) is good for both heights; the golden n(v,t) reference is
the NV_KEEP (chi BP, no restart) runs (logs/golden_1gpu/bpfix/*_keep.log), to be labelled as such.
