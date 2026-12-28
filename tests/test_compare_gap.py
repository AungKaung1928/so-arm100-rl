"""compare_gap.table: row deltas, shared cells only, mean drop over held-out cells."""
import json
import os

from compare_gap import INERT, table

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _res(rates):
    return {"cells": {k: {"success_rate": v, "success_std": 0.01} for k, v in rates.items()}}


def _last_row(md):
    return [c.strip() for c in md.splitlines()[-1].strip("|").split("|")]


def test_hand_computed_drop_skips_nominal_dr_and_unshared_cells():
    a = _res({"nominal": 1.0, "dr": 0.9, "x": 0.8, "y": 0.6, "only_a": 0.0})
    b = _res({"nominal": 0.9, "dr": 0.95, "x": 0.9, "y": 0.7, "only_b": 0.0})
    md = table(a, b)
    assert "only_a" not in md and "only_b" not in md
    assert "| x | 0.800 +- 0.010 | 0.900 +- 0.010 | +0.100 |" in md
    # held-out = x, y. a: (0.2 + 0.4) / 2 = 0.3 ; b: (0.0 + 0.2) / 2 = 0.1
    # (with dr counted, a would be 0.233 -> wrong)
    assert _last_row(md)[1:] == ["0.300", "0.100", "-0.200"]


def test_inert_cell_is_shown_but_not_averaged():
    a = _res({"nominal": 1.0, "slippery": 1.0, "x": 0.8})
    b = _res({"nominal": 1.0, "slippery": 1.0, "x": 0.9})
    md = table(a, b)
    assert "| slippery |" in md and _last_row(md)[1:] == ["0.200", "0.100", "-0.100"]
    # the saved runs agree that it is inert: identical to nominal for both policies
    for f in ("gap_nominal.json", "gap_dr.json"):
        c = json.load(open(os.path.join(ROOT, "runs", f)))["cells"]
        assert c["slippery"]["success_rate"] == c["nominal"]["success_rate"]


def test_no_drop_row_without_nominal_cell():
    md = table(_res({"x": 0.5}), _res({"x": 0.7}))
    assert "mean drop" not in md
    # nominal cells but no held-out cell: no row, not a drop of 0.000
    assert "mean drop" not in table(_res({"nominal": 1.0}), _res({"nominal": 0.9}))


def test_saved_runs_reproduce_readme_headline():
    # docs/DETAILS.md, held-out gap: mean drop 0.152 (nominal-trained) vs 0.067 (DR), -0.085
    a, b = (json.load(open(os.path.join(ROOT, "runs", f))) for f in ("gap_nominal.json", "gap_dr.json"))
    assert _last_row(table(a, b))[1:] == ["0.152", "0.067", "-0.085"]


def test_realfit_runs_match_readme_sentence():
    # docs/DETAILS.md, real_fit: real_fit: nominal-trained 0.996 ± 0.005, DR 0.992 ± 0.013; nominal cells 0.998; cost <= 0.006
    readme = " ".join(open(os.path.join(ROOT, "docs", "DETAILS.md")).read().split())
    n, d = (json.load(open(os.path.join(ROOT, "runs", f"gap_realfit_{k}.json")))["cells"] for k in ("nominal", "dr"))
    fmt = lambda c: f"{c['success_rate']:.3f} ± {c['success_std']:.3f}"
    assert f"nominal-trained {fmt(n['real_fit'])}, DR fine-tuned {fmt(d['real_fit'])}" in readme
    assert n["nominal"]["success_rate"] == 0.998 and "reproduce 0.998 exactly" in readme
    cost = max(r["nominal"]["success_rate"] - r["real_fit"]["success_rate"] for r in (n, d))
    assert f"at most {cost:.3f}" in readme


def test_results_rows_match_saved_runs():
    details = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()
    a, b = (json.load(open(os.path.join(ROOT, "runs", f))) for f in ("gap_nominal.json", "gap_dr.json"))
    drop_a, drop_b = _last_row(table(a, b))[1:3]
    assert f"| nominal-trained policy | mean drop vs own nominal | {drop_a} |" in details
    assert f"| DR fine-tuned policy (+10 M steps) | mean drop vs own nominal | {drop_b} |" in details
    pg = json.load(open(os.path.join(ROOT, "runs", "push_gate_bound.json")))
    assert (f"| PPO, lift from scratch, nominal | steps to lift ≥ 0.6 (rolling 100) | "
            f"{pg['from_scratch_steps_to_lift'] / 1e6:.3f} M |") in details
    lines = details.splitlines()
    assert any(l.startswith(f"| from scratch | {pg['from_scratch_steps_to_lift'] / 1e6:.3f} M |") for l in lines)
    # the held-out gap table appears twice (results + write-up); both copies end on this row
    held = [k for k in a["cells"] if k in b["cells"] and k not in ("nominal", "dr") + INERT]
    da, db, dd = _last_row(table(a, b))[1:]
    row = f"| **mean drop vs own nominal** ({len(held)} active held-out cells) | {da} | {db} | {dd.replace('-', '−')} |"
    assert lines.count(row) == 2, row
