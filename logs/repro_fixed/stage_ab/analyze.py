#!/usr/bin/env python3
"""Stage A/B summary: step time and agreement with the reference for each chi and configuration.

Run from the repo root:  python3 -I logs/repro_fixed/stage_ab/analyze.py [--plot out.png]

Time per step = gates + BP for C(t) (+ the C(t) product on 1GPU), mean of steps 26-40.
Reference for values: the campaign logs (gesvd): 1gpu_chi*_s40.log, 2gpu_chi*_s40.log.
"""
import argparse
import math
import os
import re

R = "logs/repro_fixed/"
A = R + "stage_ab/"
N = R + "night_1201/"


def read(path):
    """-> dict(C={step: C}, t={step: STEP t}, T={step: {col: s}}, n={step: [n_loc]})"""
    d = dict(C={}, t={}, T={}, n={})
    if not os.path.exists(path):
        return None
    for line in open(path):
        m = re.match(r"STEP (\d+)\b", line)
        if m:
            s = int(m[1])
            tt = re.search(r"\bt ([\d.]+)\s*$", line)
            c = re.search(r"C_nl ([+-][\d.]+)", line)
            if tt:
                d["t"][s] = float(tt[1])
            if c:
                d["C"].setdefault(s, float(c[1]))
        elif line.startswith("C_NL "):
            q = line.split()
            d["C"][int(q[1])] = float(q[2])
        elif line.startswith("TIME "):
            q = line.split()
            d["T"][int(q[1])] = {q[i]: float(q[i + 1]) for i in range(2, len(q), 2)}
        elif line.startswith("PAULI_NLOC "):
            q = line.split()
            d["n"][int(q[1])] = [float(x) for x in q[2:]]
    return d if d["C"] else None


def step_time(d, lo=26, hi=40):
    """gates + C(t) BP (+ product), mean over the steps lo..hi that exist; None if none."""
    v = []
    for s in range(lo, hi + 1):
        if s in d["T"]:
            T = d["T"][s]
            v.append(T["gates"] + T.get("ct_bp", 0.0) + T.get("ct_prod", 0.0))
        elif s in d["t"]:
            v.append(d["t"][s])
    return (sum(v) / len(v), len(v)) if v else (None, 0)


def diff(d, ref):
    """max |dC|, max relative dC, max |ln n/n_ref| where both > 1e-3 (early = steps 1-12, all)."""
    steps = [s for s in d["C"] if s in ref["C"]]
    dc = max(abs(d["C"][s] - ref["C"][s]) for s in steps)
    rel = max(abs(d["C"][s] - ref["C"][s]) / abs(ref["C"][s]) for s in steps)
    early = late = None
    if d["n"] and ref["n"]:
        def L(rng):
            v = [abs(math.log(a / b)) for s in rng if s in d["n"] and s in ref["n"]
                 for a, b in zip(d["n"][s], ref["n"][s]) if a > 1e-3 and b > 1e-3]
            return max(v) if v else None
        early, late = L(range(1, 13)), L(range(1, 41))
    bad = [s for s in d["C"] if (-1) ** s * d["C"][s] <= 0]
    return dc, rel, early, late, bad, len(steps)


CONFIGS = [  # name, path pattern, reference pattern
    ("1GPU, gesvd", R + "1gpu_chi{c}_s40.log", None),
    ("1GPU, gram64", A + "A1_1gpu_gram64_chi{c}.log", R + "1gpu_chi{c}_s40.log"),
    ("1GPU, gram64+cholesky64", R + "stage_a5/1gpu_gram64_chol64_chi{c}.log", R + "1gpu_chi{c}_s40.log"),
    ("one card, two streams, gesvd", N + "onecard_ct_chi{c}.log", R + "2gpu_chi{c}_s40.log"),
    ("one card, two streams, gram64", A + "B2_onecard_gram64_ct_chi{c}.log", R + "2gpu_chi{c}_s40.log"),
    ("one card, two streams, gram64+cholesky64", [R + "stage_a5/onecard_gram64_chol64_ct_chi{c}.log", R + "stage_b_mixed/onecard_ct_chi{c}.log"], R + "2gpu_chi{c}_s40.log"),
    ("two cards, gesvd", N + "twocards_ct_chi{c}.log", R + "2gpu_chi{c}_s40.log"),
    ("two cards, gram64", A + "B1_twocards_gram64_ct_chi{c}.log", R + "2gpu_chi{c}_s40.log"),
    ("two cards, gram64+cholesky64", R + "stage_b_mixed/twocards_ct_chi{c}.log", R + "2gpu_chi{c}_s40.log"),
    ("two cards two lanes, gram64+cholesky64", R + "lanes/twocards_lanes2_ct_chi{c}.log", R + "2gpu_chi{c}_s40.log"),
    ("two cards two lanes one-pass, gram64+cholesky64", R + "ct_opt/twocards_lanes2_ctopt_chi{c}.log", R + "2gpu_chi{c}_s40.log"),
]
CHIS = [40, 50, 60, 70]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    table = {}
    print(f"{'configuration':32s} chi  steps  s/step  vs 1GPU gesvd | max|dC|  rel     n_loc early  all   wrong sign")
    for chi in CHIS:
        base = read(CONFIGS[0][1].format(c=chi)) if os.path.exists(CONFIGS[0][1].format(c=chi)) else None
        tb = step_time(base)[0] if base else None
        for name, pat, refpat in CONFIGS:
            d = None
            for one in (pat if isinstance(pat, list) else [pat]):
                d = d or read(one.format(c=chi))
            if not d:
                continue
            t, n = step_time(d)
            if t is None:
                t, n = step_time(d, 1, 40)
                note = "(no steady steps yet)"
            else:
                note = ""
            table.setdefault(name, {})[chi] = t if not note else None
            line = f"{name:44s} {chi:3d}  {len(d['C']):3d}   {t:7.1f}  {(tb / t if tb and not note else float('nan')):5.2f}x"
            if refpat:
                ref = read(refpat.format(c=chi))
                if ref:
                    dc, rel, e, l, bad, ns = diff(d, ref)
                    f = lambda x: "   -   " if x is None else f"{x:.1e}"
                    line += f"        | {dc:.1e} {100 * rel:.3f}%  {f(e)}  {f(l)}  {bad if bad else 'none'}"
            print(line, note)
        print()
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
        col = {"1GPU": "#898781", "one card, two streams": "#2a78d6", "two cards": "#1baf7a", "two cards two lanes": "#eb6834", "two cards two lanes one-pass": "#0b0b0b"}
        mk = {"1GPU": "s", "one card, two streams": "o", "two cards": "^", "two cards two lanes": "D", "two cards two lanes one-pass": "*"}
        shown = {"1GPU": "one card, one stream", "one card, two streams": "one card, two streams",
                 "two cards": "two cards, one stream each",
                 "two cards two lanes": "two cards, two colour lanes each",
                 "two cards two lanes one-pass": "two cards, two lanes, one-pass C(t)"}
        fig, ax = plt.subplots(figsize=(10.4, 7.2), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(True, which="major", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ends = []
        for name, by in table.items():
            layout, svd = name.rsplit(", ", 1)
            ls = {"gesvd": (0, (4, 2)), "gram64": "-", "gram64+cholesky64": (0, (1, 1.2))}[svd]
            what = {"gesvd": "gesvd, Householder", "gram64": "mixed-precision SVD", "gram64+cholesky64": "mixed-precision SVD and QR"}[svd]
            xs = [c for c in sorted(by) if by[c]]
            if not xs:
                continue
            ax.plot(xs, [by[c] for c in xs], color=col[layout], linewidth=2, marker=mk[layout], markersize=11 if mk[layout] == "*" else 6.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, linestyle=ls)
            ends.append([xs[-1], by[xs[-1]], f"{shown[layout]}, {what}: {by[xs[-1]]:.0f} s"])
        ends.sort(key=lambda e: -e[1])
        for i in range(1, len(ends)):
            if ends[i][1] > ends[i - 1][1] / 1.12:
                ends[i][1] = ends[i - 1][1] / 1.12
        for x, y, label in ends:
            ax.text(x + 1.0, y, label, color=INK2, fontsize=9, va="center")
        ax.set_yscale("log")
        ax.set_yticks([7, 10, 15, 20, 30, 50, 100, 200, 300, 500])
        ax.set_yticklabels(["7", "10", "15", "20", "30", "50", "100", "200", "300", "500"])
        ax.minorticks_off()
        ax.set_xticks(CHIS)
        ax.set_xlim(37, 118)
        ax.set_xlabel("χ", color=INK2, fontsize=10)
        ax.set_ylabel("seconds per step, gates + BP for C(t) (steady state)", color=INK2, fontsize=10)
        ax.set_title("11×11 lattice on MI100 cards: time per step by layout and by SVD of the bond matrix\n"
                     "Dashed: campaign setting (FP32). Solid: mixed-precision SVD. Dotted: mixed-precision SVD and QR.\n"
                     "Black stars: the same plus the one-pass C(t) code (2026-12-04)",
                     color=INK, fontsize=12, loc="left", pad=10)
        fig.savefig(a.plot, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print("wrote", a.plot)


if __name__ == "__main__":
    main()
