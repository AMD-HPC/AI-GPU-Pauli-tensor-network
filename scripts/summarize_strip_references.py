#!/usr/bin/env python3
"""Table: on strips where the double layer can be contracted exactly, compare the mean of the
Pauli-weight map over 80 steps for
  exact   the exact double-layer contraction (exact_ladder_nvt.py for 2 rows, exact_strip_nvt.py)
  squared the program's BP on the squared network (diagonal messages, the *_dump.log runs)
  matrix  the program's BP on the double layer (NV_FULL=1, the *_full.log runs)

Run from the repo root:  python3 scripts/summarize_strip_references.py
"""
import os
import numpy as np

R = "logs/repro_fixed/normbp/"
CASES = [  # label, squared-network log, matrix-message log, exact maps (or ladder table), kind
    ("2x41 chi=10", "ladder_2x41_chi10_dump.log", "ladder_2x41_chi10_full.log", "exact_ladder_chi10_steps1_80.txt", "ladder"),
    ("3x41 chi=8", "strip_3x41_chi8_dump.log", "strip_3x41_chi8_full.log", "exact_3x41_chi8_maps.txt", "maps"),
    ("3x41 chi=10", "strip_3x41_chi10_dump.log", "strip_3x41_chi10_full.log", "exact_3x41_chi10_maps.txt", "maps"),
    ("5x41 chi=4", "strip_5x41_chi4_dump.log", "strip_5x41_chi4_full.log", "exact_5x41_chi4_maps.txt", "maps"),
    ("5x41 chi=5", "strip_5x41_chi5_dump.log", "strip_5x41_chi5_full.log", "exact_5x41_chi5_maps.txt", "maps"),
]


def program(fname):
    maps, lnz = {}, []
    for line in open(R + fname, errors="replace"):
        q = line.split()
        if line.startswith("PAULI_NLOC "):
            maps[int(q[1])] = np.array(q[2:], float)
        elif line.startswith("NV_LNZ "):
            lnz.append(float(q[1]))
    return maps, lnz


def exact_means(fname, kind):
    out, site = {}, {}
    for line in open(R + fname):
        q = line.split()
        if kind == "maps" and q and q[0] == "EXACT":
            site[int(q[1])] = np.array(q[2:], float)
            out[int(q[1])] = site[int(q[1])].mean()
        elif kind == "ladder" and q and q[0].isdigit():
            out[int(q[0])] = float(q[3])
    return out, site


def jump(means):
    """first step with |change of the mean| > 0.05, and the largest change."""
    t = sorted(means)
    d = np.abs(np.diff([means[k] for k in t]))
    first = next((t[i + 1] for i in range(len(d)) if d[i] > 0.05), None)
    return first, d.max()


def main():
    print(f"{'strip':12s} | exact: largest step change, range of the mean | squared: jump, largest change | "
          f"matrix: jump, largest change, mean |matrix-exact|, largest, largest at a site, ln Z range")
    for label, fs, fm, fe, kind in CASES:
        if not all(os.path.exists(R + f) for f in (fs, fm, fe)):
            print(f"{label:12s} | (files missing)")
            continue
        ex, ex_site = exact_means(fe, kind)
        sq, _ = program(fs)
        mx, lnz = program(fm)
        js, ds = jump({t: sq[t].mean() for t in sq})
        jm, dm = jump({t: mx[t].mean() for t in mx})
        je, de = jump(ex)
        common = [t for t in sorted(ex) if t in mx]
        diff = np.array([abs(mx[t].mean() - ex[t]) for t in common])
        site = max((abs(mx[t] - ex_site[t]).max() for t in common if t in ex_site), default=float("nan"))
        z = f"{min(lnz):.2f} to {max(lnz):.2f}" if lnz else "n/a"
        print(f"{label:12s} | {de:.4f}, {min(ex.values()):.4f}-{max(ex.values()):.4f} (jump {je}) | "
              f"{js}, {ds:.3f} | {jm}, {dm:.4f}, {diff.mean():.4f}, {diff.max():.4f}, {site:.3f}, {z}")


if __name__ == "__main__":
    main()
