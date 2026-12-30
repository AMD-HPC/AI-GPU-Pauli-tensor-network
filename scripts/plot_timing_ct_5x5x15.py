#!/usr/bin/env python3
"""
plot_timing_ct_5x5x15.py — gate and BP wall time per step (chi=17, 5x5x15)
with |C(t)| on a second y-axis.

Usage:  python3 scripts/plot_timing_ct_5x5x15.py
Output: figs/timing_ct_5x5x15.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG  = os.path.join(REPO, "logs/zslab_5x5x15_k3_chi17_c188.log")
FIGS = os.path.join(REPO, "figs")
os.makedirs(FIGS, exist_ok=True)

steps, gates, ctbp, total, ct = [], [], [], [], []

with open(LOG) as f:
    time_buf = {}
    for line in f:
        if line.startswith("TIME"):
            p = line.split()
            t = int(p[1])
            time_buf[t] = dict(gates=float(p[3]), ctbp=float(p[5]), total=float(p[7]))
        elif line.startswith("C_NL"):
            p = line.split()
            t = int(p[1])
            if t in time_buf:
                steps.append(t)
                gates.append(time_buf[t]["gates"])
                ctbp.append(time_buf[t]["ctbp"])
                total.append(time_buf[t]["total"])
                ct.append(abs(float(p[2])))

steps = np.array(steps)
gates = np.array(gates)
ctbp  = np.array(ctbp)
ct    = np.array(ct)

fig, ax1 = plt.subplots(figsize=(7, 4.5))

# timing bars
width = 0.4
ax1.bar(steps - width/2, gates, width, color="#4477aa", label="Gates")
ax1.bar(steps - width/2, ctbp,  width, bottom=gates, color="#66aadd", label="$C(t)$ BP")
ax1.set_xlabel("Trotter step $t$", fontsize=12)
ax1.set_ylabel("Wall time per step (s)", fontsize=11, color="#333333")
ax1.set_ylim(0, 360)
ax1.tick_params(axis="y", labelcolor="#333333")
ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)
ax1.grid(True, axis="y", lw=0.3, alpha=0.5)

# |C(t)| on right axis
ax2 = ax1.twinx()
ax2.plot(steps, ct, "o-", color="#cc3311", lw=2, ms=5, label=r"$|C(t)|$")
ax2.set_ylabel(r"$|C(t)|$", fontsize=11, color="#cc3311")
ax2.set_ylim(0, 1.05)
ax2.tick_params(axis="y", labelcolor="#cc3311")
ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)

ax1.set_title(r"$5\times5\times15$ cubic lattice, $\chi=17$, three AMD MI100 GPUs",
              fontsize=10)
ax1.set_xticks(steps)
plt.tight_layout()

out = os.path.join(FIGS, "timing_ct_5x5x15.png")
plt.savefig(out, dpi=150)
print(f"Saved {out}")

# summary
print(f"\nStep  Gates(s)  C(t)BP(s)  |C(t)|")
for i, t in enumerate(steps):
    print(f"  {t:2d}   {gates[i]:6.1f}    {ctbp[i]:6.2f}    {ct[i]:.4f}")
