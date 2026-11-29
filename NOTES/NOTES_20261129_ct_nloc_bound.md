# A Consistency Bound Between C(t) and n(v,t): n(center,t) ≥ C(t)² (2026-11-29)

*Paolo and Dario's son. The bound came up on 2026-11-28/29 while looking at the MI355
logs; it was not used before in this project.*

## The bound

Write the evolved operator in the Pauli basis, O(t) = Z_c(t) = Σ_P c_P(t) P, with the
Hilbert–Schmidt normalization Tr[A†B]/2^N. Unitary evolution keeps Σ_P c_P² = 1 and
keeps the operator traceless, so the all-identity string has c = 0.

- C(t) = Tr[Z_c(t) Z_c]/2^N is the coefficient of **one** string: Z at the center, I
  everywhere else.
- n(v,t) is the weight of all strings that are non-identity at site v:
  n(v,t) = Σ_{P: P_v ≠ I} c_P².

The string "Z at the center" is non-identity at the center, so it is one of the terms
in n(center,t):

    n(center, t) ≥ C(t)²                                   (1)

Every string with non-zero coefficient is non-identity on at least one site, so

    Σ_v n(v, t) ≥ 1                                         (2)

(the left side is the mean number of non-identity sites, the operator size).

Consequences:
- If n(center,t) = 0 then C(t) = 0.
- n(v,t) can never be zero at every site.
- A run that reports a clearly non-zero C(t) together with n(center,t) ≈ 0, or an
  all-zero map, has a broken measurement of one of the two.

## How to apply it

- n(v,t) here is the per-site probability. In the logs that is **`PAULI_NLOC`**
  (n_loc(v) = (w_X+w_Y+w_Z)_v / f_v), not the share `PAULI_NL`
  (= n_loc(v)·f_v/Σ_u f_u), which carries the per-site weight factor and does not obey
  (1) or (2) by itself.
- Both C(t) and n_loc are Bethe/BP estimates after truncation, so (1) and (2) hold
  approximately. A violation by much more than the truncation error is a red flag.
- It is cheap: one number per cycle. `logs/long40/summarize_long40.py` now prints
  min over cycles of n_loc(center) − C(t)² and min of Σ_v n_loc for both runs.
- It complements the other self-checks: the sign alternation of C(t) in the kick
  model, and 1GPU/2GPU agreement of n_loc.

## Our runs (fixed code)

| run | cycles | min over t of n_loc(center) − C² | at | min over t of Σ_v n_loc |
|-----|--------|-----------------------------------|----|--------------------------|
| 1GPU χ=10 | 40 | +0.164 (0.9988 vs 0.8349) | t=1 | 1.244 |
| 2GPU χ=10 | 40 | +0.164 | t=1 | 1.244 |
| 1GPU χ=40 | 40 | +0.164 | t=1 | 1.244 |
| 2GPU χ=40 | 40 | +0.164 | t=1 | 1.244 |

The bound is tightest at the first step, where almost all the weight is still the
single string Z_c. Later the center keeps a large weight while C(t) decays: at cycle
40, n_loc(center) = 0.53 with C² = 0.051 (χ=10) and 0.51 with C² = 0.0027 (χ=40).

## The MI355 run seen through the bound

`logs/mi355x_20260519/11x11_chi100_n70_all.log` (see
`NOTES_20261129_mi355_norm_inf.md`): from layer 17 on C(t) is 0.07 → 0.03, so C² is
0.005 → 0.001, while the logged n at the center is 0.0000 and layer 14 is zero at
every site. By (1) and (2) these cannot both be physical. The log's own `norm` column
(0 at layers 14–15, inf from 16) points to the n(r,t)/norm measurement, not to C(t).
This agrees with what was understood at the time of that run: the norm was known to
have numerical problems, and C(t), computed separately in log space, was the result
that could be trusted. C(t) from that run remains a proper result.

One caveat on the earlier note: the argument "logged values × 121 exceed 1" is not
airtight, because the logged quantity is a share of the total weight and can exceed
1/121 when the weight is uneven. The norm column, the all-zero layer 14 and bound (1)
are the solid evidence.

## What this round of experiments is for

The reruns in `NOTES_20261129_repro_checklist.md` (QR race fixed, per-site n_loc,
correct 2GPU C(t), the bound above as a check) are there so that the repository has
better code and better plots from now on. The papers already published cannot be
changed; the MI355 is no longer available, so that run cannot be repeated.

---

*Paolo D'Alberto (AMD) · notes with Claude (Anthropic)*
