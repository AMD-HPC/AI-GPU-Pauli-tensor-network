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
