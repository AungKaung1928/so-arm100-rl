"""Merge two eval_gap.py results into the headline table:
nominal-trained vs DR-trained, per held-out physics, with the delta. The mean drop leaves out
the in-range `dr` cell and the inert `slippery` cell.

    python compare_gap.py runs/gap_nominal.json runs/gap_dr.json
"""
import json
import sys

INERT = ("slippery",)   # friction 0.3x never reaches the contact (docs/DETAILS.md): equals nominal, so not averaged


def table(a, b, name_a="nominal-trained", name_b="DR-trained"):
    cells = [k for k in a["cells"] if k in b["cells"]]
    lines = [f"| physics | {name_a} | {name_b} | delta (DR - nominal) |", "|---|---|---|---|"]
    for k in cells:
        ra, rb = a["cells"][k], b["cells"][k]
        lines.append(f"| {k} | {ra['success_rate']:.3f} +- {ra['success_std']:.3f} "
                     f"| {rb['success_rate']:.3f} +- {rb['success_std']:.3f} "
                     f"| {rb['success_rate'] - ra['success_rate']:+.3f} |")
    base_a = a["cells"].get("nominal", {}).get("success_rate")
    base_b = b["cells"].get("nominal", {}).get("success_rate")
    held = [k for k in cells if k not in ("nominal", "dr") + INERT]
    if base_a is not None and base_b is not None and held:
        gap_a = sum(base_a - a["cells"][k]["success_rate"] for k in held) / len(held)
        gap_b = sum(base_b - b["cells"][k]["success_rate"] for k in held) / len(held)
        lines.append(f"| **mean drop vs own nominal** | {gap_a:.3f} | {gap_b:.3f} | {gap_b - gap_a:+.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    print(f"task {a['task']}, {a['episodes']} episodes x {a['seeds']} seeds per cell\n")
    print(table(a, b))
    alone = sorted(set(a["cells"]) ^ set(b["cells"]))
    if alone:
        print(f"\nleft out, in one file only: {', '.join(alone)}")
