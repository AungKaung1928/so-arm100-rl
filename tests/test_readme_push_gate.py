"""README push-gate bound must match runs/push_gate_bound.json (written by tools/push_gate_bound.py)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = " ".join(open(os.path.join(ROOT, "docs", "DETAILS.md")).read().split())
B = json.load(open(os.path.join(ROOT, "runs", "push_gate_bound.json")))


def test_push_gate_sentence_matches_json():
    f = B["first_step_push_at_gate"]
    assert f"first reached 0.5 at {f['0.5']:,} steps and 0.15 at {f['0.15']:,}" in README
    assert f"lift from scratch reached 0.6 at {B['from_scratch_steps_to_lift']:,} in total" in README
    g0 = B["max_gate_promoting_before_scratch"]
    assert f"any push gate above {g0} (in steps of 0.05) loses" in README
    assert f"0.1 was first reached at {f['0.1']:,} steps" in README
    assert f"A gate of {g0} promotes after {f[str(g0)]:,} steps" in README
    # the bound itself: every gate above g0 first reached after from-scratch finished, or never
    assert all(s is None or s > B["from_scratch_steps_to_lift"] for g, s in f.items() if float(g) > g0)
    assert B["push_peak"] < 0.8      # the default gate was never reached


def test_at_a_glance_diagram_matches_json():
    assert f"rolling success peaked {B['push_peak']:.2f} at" in README                   # curriculum push node
    assert f"lift ≥ 0.6 at {B['from_scratch_steps_to_lift'] / 1e6:.3f} M steps" in README  # nominal node
