"""Merges the per-seed evaluations of kaggle/run_seeds.py and applies the decision rule of kaggle/PLAN.md.

    python kaggle/merge_seeds.py --seeds 1 2 3 4 [--runs runs] [--out runs/dr_seeds.json]
"""
import argparse
import json
import math
import os
import statistics

ARMS = ("nom20", "nom30", "dr30")
HELD = ("heavy", "weak", "laggy", "noisy", "small")     # slippery is inert: compare_gap.py
T975 = {2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646}   # Student t, two-sided 95 %, by df


def interval(xs):
    """Mean, sample sd and 95 % t interval over training seeds."""
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    half = T975[len(xs) - 1] * sd / math.sqrt(len(xs))
    return {"per_seed": xs, "mean": m, "sd": sd, "ci95": [m - half, m + half]}


def conclusion(g, h):
    (g_lo, g_hi), h_lo = g["ci95"], h["ci95"][0]
    if g_hi < 0:
        return "the DR fine-tune makes the drop larger"
    if g_lo <= 0:
        return "no effect of DR shown"
    if h_lo <= 0:
        return "the drop is smaller, but better held-out success is not shown"
    return "the DR fine-tune shrinks the held-out drop, beyond the same amount of extra training"


def merge(evals):
    """evals: {arm: [cells of seed 1, cells of seed 2, ...]}, cells: {physics: success rate}."""
    cells = list(evals["nom20"][0])
    held = {a: [statistics.mean(c[k] for k in HELD) for c in evals[a]] for a in ARMS}
    drop = {a: [c["nominal"] - h for c, h in zip(evals[a], held[a])] for a in ARMS}
    no_lag = {a: [c["nominal"] - statistics.mean(c[k] for k in HELD if k != "laggy") for c in evals[a]] for a in ARMS}
    diff = lambda xs, ys: interval([x - y for x, y in zip(xs, ys)])
    cell = lambda a, k: [c[k] for c in evals[a]]
    g, h = diff(drop["nom30"], drop["dr30"]), diff(held["dr30"], held["nom30"])
    ratio = statistics.mean(drop["dr30"]) / statistics.mean(drop["nom30"]) if statistics.mean(drop["nom30"]) > 0 else None
    end = conclusion(g, h)
    return {
        "cells": {a: {k: interval(cell(a, k)) for k in cells} for a in ARMS},
        "drop": {a: interval(drop[a]) for a in ARMS}, "held": {a: interval(held[a]) for a in ARMS},
        "G_drop_nom30_minus_dr30": g, "H_held_dr30_minus_nom30": h,
        "drop_ratio_dr30_over_nom30": ratio, "conclusion": end,
        "halves": end.startswith("the DR fine-tune shrinks") and ratio is not None and ratio <= 0.5,
        "no_decision_attached": {
            "dr30_minus_nom30_per_cell": {k: diff(cell("dr30", k), cell("nom30", k)) for k in cells},
            "G_without_laggy": diff(no_lag["nom30"], no_lag["dr30"]),
            "old_comparison_drop_nom20_minus_dr30": diff(drop["nom20"], drop["dr30"]),
            "more_training_drop_nom20_minus_nom30": diff(drop["nom20"], drop["nom30"]),
            "more_training_laggy_nom30_minus_nom20": diff(cell("nom30", "laggy"), cell("nom20", "laggy")),
        },
    }


def load(runs, seeds):
    evals = {a: [] for a in ARMS}
    for a in ARMS:
        for s in seeds:
            with open(os.path.join(runs, f"gap_seeds_{a}_s{s}.json")) as f:     # a missing seed stops the merge
                d = json.load(f)
            if (d["episodes"], d["seeds"], d["ckpt"]) != (100, 5, f"runs/{a}_s{s}/policy.pt"):
                raise SystemExit(f"{a} seed {s}: not the planned evaluation: {d['episodes']} x {d['seeds']}, {d['ckpt']}")
            evals[a].append({k: c["success_rate"] for k, c in d["cells"].items()})
    return evals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="every planned seed")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/dr_seeds.json")
    args = ap.parse_args()
    result = {"train_seeds": args.seeds, **merge(load(args.runs, args.seeds))}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    show = lambda r: f"{r['mean']:+.3f}, 95 % {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f}"
    for arm in ARMS:
        print(f"{arm}: drop {show(result['drop'][arm])} | held-out success {show(result['held'][arm])}")
    print("G", show(result["G_drop_nom30_minus_dr30"]))
    print("H", show(result["H_held_dr30_minus_nom30"]))
    print(result["conclusion"], "| halves:", result["halves"])
