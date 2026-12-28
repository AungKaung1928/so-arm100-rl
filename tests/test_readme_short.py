"""The short README repeats rows and numbers of docs/DETAILS.md, which the other README tests check."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORT = open(os.path.join(ROOT, "README.md")).read()
DETAILS = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()


def test_short_rows_are_copies():
    rows = [l for l in SHORT.splitlines() if l.startswith("| ") and not l.startswith("| method |")]
    assert len(rows) == 5
    for l in rows:
        assert l in DETAILS.splitlines(), l


def test_short_numbers_in_details():
    flat = " ".join(DETAILS.split())
    assert "0.152 → 0.067" in SHORT
    # the headline and the plot's alt text each carry the laggy lead: check both lines, not one substring
    import json
    lag = json.load(open(os.path.join(ROOT, "runs", "dr_ab.json")))["cells"]["laggy"]
    lead = "+{:.3f} ± {:.3f}".format(*lag["diff_mean_sd"])
    head = [l for l in SHORT.splitlines() if l.startswith("PPO for")]
    alt = [l for l in SHORT.splitlines() if l.startswith("<img")]
    n, k = len(lag["diff"]), sum(d > 0 for d in lag["diff"])
    assert len(head) == 1 and f"in {k} of {n} seeds, {lead}" in head[0]
    assert len(alt) == 1 and f"{n} training seeds" in alt[0] and f"ahead in {k} of {n} seeds, {lead}." in alt[0]
    assert "| laggy | 0.559 +- 0.121 | 0.681 +- 0.119 | +0.122 +- 0.188 |" in DETAILS
    assert "0.152 → 0.067" in flat and f"B is ahead in {k} of {n} seeds" in flat


def test_the_old_headline_is_called_one_run_and_the_six_seed_check_matches():
    import json
    load = lambda f: json.load(open(os.path.join(ROOT, "runs", f)))["cells"]["laggy"]["success_rate"]
    six, nominal = [load(f"gap_ab_full_s{s}.json") for s in range(6)], load("gap_nominal.json")
    assert "halves the drop, 0.152 → 0.067. That was one training run," in SHORT
    assert (f"gives {min(six):.3f} to {max(six):.3f} on `laggy`, mean {sum(six) / 6:.3f}, above {nominal:.3f} "
            f"in {sum(x > nominal for x in six)} of 6") in SHORT


def test_dr_ab_plot_rebuilds_from_runs(tmp_path):
    import subprocess
    import sys

    import pytest
    assert '<img src="docs/media/dr_ab.png"' in SHORT
    assert os.path.exists(os.path.join(ROOT, "docs", "media", "dr_ab.png"))
    pytest.importorskip("matplotlib")
    out = tmp_path / "dr_ab.png"
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot_dr_ab.py"),
                    os.path.join(ROOT, "runs", "dr_ab.json"), str(out)], check=True)
    assert out.stat().st_size > 10_000


def test_laggy_gain_and_the_corrected_mean_drop_match_the_gap_runs():
    import json
    load = lambda f: json.load(open(os.path.join(ROOT, "runs", f)))
    nominal, dr = load("gap_nominal.json"), load("gap_dr.json")
    rate = lambda d, c: d["cells"][c]["success_rate"]
    assert f"`laggy`: {rate(nominal, 'laggy'):.3f} → {rate(dr, 'laggy'):.3f} success" in SHORT
    active = ("heavy", "weak", "laggy", "noisy", "small")
    drop = lambda d, cells: sum(rate(d, "nominal") - rate(d, c) for c in cells) / len(cells)
    assert f"halves the drop, {drop(nominal, active):.3f} → {drop(dr, active):.3f}. That was" in SHORT
    six = active + ("slippery",)
    assert rate(nominal, "slippery") == rate(nominal, "nominal") and rate(dr, "slippery") == rate(dr, "nominal")
    was = [{**d, "cells": {**d["cells"], **d["cells_before_2026-12-28"]}} for d in (nominal, dr)]
    assert f"was given as {drop(was[0], six):.3f} → {drop(was[1], six):.3f} over 6 cells" in SHORT
    assert f"was given as {drop(was[0], active):.3f}, now {drop(nominal, active):.3f}." in SHORT
    for d in (nominal, dr):
        assert (d["episodes"], d["seeds"]) == (100, 5)
    assert "100 episodes × 5 seeds per held-out physics cell (heavy, weak, laggy, noisy, small)" in SHORT
