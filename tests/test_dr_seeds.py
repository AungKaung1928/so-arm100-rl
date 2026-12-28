"""kaggle/: the multi-seed DR experiment. Runner end to end on a tiny budget, decision rule, scene separation."""
import json
import os
import statistics
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kaggle"))
import make_notebook  # noqa: E402
import merge_seeds as ms  # noqa: E402
import run_seeds  # noqa: E402


def cells(nominal=1.0, laggy=0.5, other=0.9):
    return {"nominal": nominal, "laggy": laggy, **{k: other for k in ("heavy", "weak", "noisy", "small")}}


def test_training_start_values_are_not_evaluation_values():
    evaluation = {10_007 * e + j for e in range(5) for j in range(100)}
    for s in range(1, 9):
        assert not evaluation & {1000 * s + i for i in range(8)}
    assert evaluation & set(range(8))       # seed 0, the published run, starts on evaluation scenes


def test_drop_by_hand_and_t_interval_against_scipy_values():
    r = ms.merge({"nom20": [cells()] * 4, "nom30": [cells(laggy=x) for x in (0.5, 0.6, 0.5, 0.6)], "dr30": [cells(laggy=0.8)] * 4})
    # drop = 1 - (4 x 0.9 + laggy) / 5
    assert r["drop"]["nom20"]["per_seed"] == pytest.approx([0.18] * 4)
    assert r["G_drop_nom30_minus_dr30"]["per_seed"] == pytest.approx([0.06, 0.04, 0.06, 0.04])
    # scipy.stats.t.interval(0.95, 3, loc=mean, scale=sem) of 0.06, 0.04, 0.06, 0.04
    assert r["G_drop_nom30_minus_dr30"]["ci95"] == pytest.approx([0.031626, 0.068374], abs=1e-5)
    assert r["conclusion"].startswith("the DR fine-tune shrinks") and not r["halves"]
    assert r["no_decision_attached"]["G_without_laggy"]["mean"] == pytest.approx(0)


@pytest.mark.parametrize("control, dr, start", [
    ([cells(laggy=x) for x in (0.5, 0.6, 0.5)], [cells(laggy=x) for x in (0.6, 0.5, 0.5)], "no effect"),
    ([cells(laggy=x) for x in (0.8, 0.81, 0.8)], [cells(laggy=0.4)] * 3, "the DR fine-tune makes the drop larger"),
    # nominal falls by 0.1, held-out success is the same: a smaller drop that is no gain
    ([cells(other=x) for x in (0.9, 0.91, 0.9)], [cells(nominal=0.9, other=x) for x in (0.9, 0.91, 0.9)], "the drop is smaller, but"),
])
def test_decision_rule(control, dr, start):
    r = ms.merge({"nom20": control, "nom30": control, "dr30": dr})
    assert r["conclusion"].startswith(start) and not r["halves"]


def test_plan_states_every_conclusion_of_the_code():
    plan = " ".join(open(os.path.join(ROOT, "kaggle", "PLAN.md")).read().split())
    iv = lambda lo, hi: {"ci95": [lo, hi]}
    for g, h in ((iv(1, 2), iv(1, 2)), (iv(1, 2), iv(-1, 1)), (iv(-1, 1), iv(1, 2)), (iv(-2, -1), iv(1, 2))):
        assert ms.conclusion(g, h) in plan


def test_control_and_dr_commands_differ_only_in_dr(tmp_path):
    a = run_seeds.parse(["--seeds", "3", "--out", str(tmp_path)])
    control, dr = (run_seeds.command(str(tmp_path), f"train_{arm}_s3", a) for arm in ("nom30", "dr30"))
    assert [(x, y) for x, y in zip(control, dr) if x != y] == [("runs/nom30_s3", "runs/dr30_s3"), ("none", "full")]
    assert control[-1] == "runs/nom20_s3/policy.pt" and "10000000" in control


def test_notebook_code_compiles():
    nb = make_notebook.build("abc123", "--seeds 1 2 --jobs 2")
    text = ["".join(c["source"]) for c in nb["cells"]]
    assert "git checkout -q abc123" in text[1] and "HERE" not in "".join(text)
    for t in text:
        if not t.startswith("%%"):
            compile(t, "cell", "exec")


def test_runner_stops_at_the_budget_continues_and_merges(tmp_path):
    out = str(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    cmd = [sys.executable, os.path.join(ROOT, "kaggle", "run_seeds.py"), "--seeds", "1", "--out", out, "--jobs", "3",
           "--steps-nominal", "3072", "--steps-finetune", "2048", "--episodes", "1", "--poll", "0.2"]
    r = subprocess.run(cmd + ["--budget-h", "0.0002"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 75, r.stdout + r.stderr
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=400)
    assert r.returncode == 0, r.stdout + r.stderr
    for arm, steps in (("nom20", 3072), ("nom30", 2048), ("dr30", 2048)):
        s = json.load(open(os.path.join(out, "runs", f"{arm}_s1", "summary.json")))
        assert s["finished"] and s["steps"] == steps and s["config"]["dr"] == ("full" if arm == "dr30" else "none")
        gap = json.load(open(os.path.join(out, "runs", f"gap_seeds_{arm}_s1.json")))
        assert set(gap["cells"]) >= {"nominal", "dr", "real_fit", *ms.HELD}
    with pytest.raises(SystemExit, match="not the planned evaluation"):     # 1 episode is not the protocol
        ms.load(os.path.join(out, "runs"), [1])
    assert subprocess.run(cmd + ["--episodes", "2"], capture_output=True, env=env).returncode == 1    # other settings
