#!/usr/bin/env python3
"""
plot_timing_ct_5x5x15.py — gate and BP wall time per step (chi=17, 5x5x15)
with |C(t)| on a second y-axis.

Shows two SVD variants: gesvd (default) and gram64+cholesky64 (mixed precision).

Usage:  python3 scripts/plot_timing_ct_5x5x15.py
Output: figs/timing_ct_5x5x15.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(REPO, "figs")
os.makedirs(FIGS, exist_ok=True)

LOGS = {
    "gesvd":   "logs/zslab_5x5x15_k3_chi17_c188.log",
    "gram64":  "logs/zslab_5x5x15_k3_chi17_gram64_c188.log",
}


def parse_log(path):
    steps, gates, ctbp, ct = [], [], [], []
    time_buf = {}
    with open(path) as f:
        for line in f:
            if line.startswith("TIME"):
                p = line.split()
                t = int(p[1])
                time_buf[t] = dict(gates=float(p[3]), ctbp=float(p[5]))
            elif line.startswith("C_NL"):
                p = line.split()
                t = int(p[1])
                if t in time_buf:
                    steps.append(t)
                    gates.append(time_buf[t]["gates"])
                    ctbp.append(time_buf[t]["ctbp"])
                    ct.append(abs(float(p[2])))
    return (np.array(steps), np.array(gates), np.array(ctbp), np.array(ct))


data = {k: parse_log(os.path.join(REPO, v)) for k, v in LOGS.items()}

steps = data["gesvd"][0]   # same steps for both

fig, ax1 = plt.subplots(figsize=(7, 4.5))

# Gates: solid for gesvd, dashed for gram64
ax1.plot(steps, data["gesvd"][1],  "s-",  color="#4477aa", lw=2, ms=5,
         label="Gates (gesvd)")
ax1.plot(steps, data["gram64"][1], "s--", color="#4477aa", lw=2, ms=5,
         alpha=0.6, label="Gates (gram64)")

# C(t) BP: solid for gesvd, dashed for gram64
ax1.plot(steps, data["gesvd"][2],  "^-",  color="#66aadd", lw=2, ms=5,
         label="$C(t)$ BP (gesvd)")
ax1.plot(steps, data["gram64"][2], "^--", color="#66aadd", lw=2, ms=5,
         alpha=0.6, label="$C(t)$ BP (gram64)")

ax1.set_xlabel("Trotter step $t$", fontsize=12)
ax1.set_ylabel("Wall time per step (s)", fontsize=11, color="#333333")
ax1.set_ylim(0, 220)
ax1.tick_params(axis="y", labelcolor="#333333")
ax1.legend(loc="center left", fontsize=8, framealpha=0.9)
ax1.grid(True, axis="y", lw=0.3, alpha=0.5)

# |C(t)| on right axis (gesvd only — gram64 agrees to 4 sig figs)
ax2 = ax1.twinx()
ax2.plot(steps, data["gesvd"][3], "o-", color="#cc3311", lw=2, ms=5,
         label=r"$|C(t)|$")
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

# summary table
print(f"\n{'step':>4}  {'gates_gesvd':>12}  {'gates_gram64':>13}  "
      f"{'speedup':>8}  {'|C(t)|':>8}")
sg, gg = data["gesvd"][1], data["gram64"][1]
ct = data["gesvd"][3]
for i, t in enumerate(steps):
    spd = sg[i] / gg[i] if gg[i] > 0 else float("nan")
    print(f"{t:>4}  {sg[i]:>12.1f}  {gg[i]:>13.1f}  {spd:>8.2f}×  {ct[i]:>8.4f}")
