#!/usr/bin/env python3
"""Table: 11x11, one card, source at the center, 40 steps, chi = 20 ... 60. Per bond dimension,
over steps 21-40: time of the gates, of the chi BP and of the chi x chi BP per step (median),
and the number of rounds each BP needs to converge at a step (median and largest).

Rounds of a step = rounds of the first pass (up to 20, it stops when no message changes by more
than 1e-5) + further rounds to the same tolerance (limit 200) + the pass before the read-out.
They are printed by the runs made with NV_DIAG=1 (..._rounds.log): "[bp_norm] ... rounds N" twice
per step and "[bp_interleaved] iter=N" once.
  chi BP        11x11_k1_chi{CHI}_c5_5_chi_rounds.log       one stream
  chi x chi BP  11x11_k1_chi{CHI}_c5_5_full_s3_rounds.log   three streams (NV_STREAMS=3)

Run from the repo root:  python3 scripts/summarize_11x11_bp_cost.py
"""
import os
import re
import numpy as np

R = "logs/repro_fixed/normbp/"
CHIS = [20, 30, 40, 50, 60]


def read(fname):
    gates, bp, rounds, cur = [], [], [], 0
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if line.startswith("[bp_norm]"):
            cur += int(re.search(r"rounds (\d+)", line).group(1))
        elif line.startswith("[bp_interleaved]"):
            cur += int(line.split("iter=")[1].split()[0])
        elif line.startswith("TIME "):
            g = lambda k: float(q[q.index(k) + 1])
            gates.append(g("gates")); bp.append(g("bp_il") + g("profile")); rounds.append(cur); cur = 0
    return np.array(gates), np.array(bp), np.array(rounds)


print("chi | gates s/step | chi BP: s/step, rounds median, largest (step) | chi x chi BP: s/step, rounds median, largest (step) | "
      "whole run chi BP, chi x chi BP (s)")
for chi in CHIS:
    fa, fb = f"11x11_k1_chi{chi}_c5_5_chi_rounds.log", f"11x11_k1_chi{chi}_c5_5_full_s3_rounds.log"
    if not all(os.path.exists(R + f) and "exit=0" in open(R + f, errors="replace").read()[-200:] for f in (fa, fb)):
        print(f"{chi} | (runs not complete)")
        continue
    ga, ba, ra = read(fa)
    gb, bb, rb = read(fb)
    s = slice(20, 40)
    print(f"{chi} | {np.median(ga[s]):.1f} | {np.median(ba[s]):.1f}, {int(np.median(ra[s]))}, {ra.max()} ({ra.argmax() + 1}) | "
          f"{np.median(bb[s]):.1f}, {int(np.median(rb[s]))}, {rb.max()} ({rb.argmax() + 1}) | "
          f"{(ga + ba).sum():.0f} gates+BP, {(gb + bb).sum():.0f} gates+BP")
