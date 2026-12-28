"""Every per-cell row of the two README gap tables matches the saved eval JSONs."""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = open(os.path.join(ROOT, "docs", "DETAILS.md")).read()


def _cells(*names):
    out = {}
    for n in names:
        out.update(json.load(open(os.path.join(ROOT, "runs", n)))["cells"])
    return out


def _tables(header):
    """Every table under this header line (the README repeats one): [{cell: [col1, col2, delta]}]."""
    starts = [m.start() for m in re.finditer(re.escape(header), README)]
    assert starts, header
    return [_rows(README[i:].splitlines()[2:]) for i in starts]


def _rows(lines):
    """{cell: [col1, col2, delta]} until the table ends; cell = first word of the label."""
    rows = {}
    for line in lines:
        if not line.startswith("|"):
            break
        c = [x.strip().replace("**", "").replace("−", "-") for x in line.strip("|").split("|")]
        if not c[0].startswith("mean drop"):
            rows[c[0].split()[0]] = c[1:]
    return rows


def _check(rows, a, b):
    fmt = lambda x: f"{x['success_rate']:.3f} ± {x['success_std']:.3f}"
    assert rows and set(rows) <= set(a) & set(b), sorted(rows)
    for k, (ca, cb, d) in rows.items():
        assert ca == fmt(a[k]), (k, ca, fmt(a[k]))
        assert cb == fmt(b[k]), (k, cb, fmt(b[k]))
        assert d == f"{b[k]['success_rate'] - a[k]['success_rate']:+.3f}", (k, d)


def test_nominal_vs_dr_table():
    tables = _tables("| physics | nominal-trained | DR fine-tuned | delta |")
    assert len(tables) == 2  # results section + reproduce section
    for rows in tables:
        assert len(rows) == 8
        _check(rows, _cells("gap_nominal.json"), _cells("gap_dr.json"))


def test_dr_vs_dr_real_table():
    (rows,) = _tables("| physics | DR fine-tuned | `--dr real` fine-tuned | delta |")
    assert len(rows) == 9
    # the DR policy's real_fit cell was evaluated separately (runs/gap_realfit_dr.json)
    _check(rows, _cells("gap_dr.json", "gap_realfit_dr.json"), _cells("gap_real.json"))


def test_every_physics_table_is_checked():
    # 3 gap tables here + the DR A/B, arm C and two arm D tables (tests/test_readme_dr_ab.py)
    assert len(re.findall(r"^\| physics \|", README, re.M)) == 7


def test_mean_drop_rows_and_diagram_match_runs():
    """The 'mean drop' row of both nominal-vs-DR tables and the At-a-glance diagram, from compare_gap.table."""
    from compare_gap import table
    a, b = (json.load(open(os.path.join(ROOT, "runs", f))) for f in ("gap_nominal.json", "gap_dr.json"))
    last = table(a, b).splitlines()[-1]
    drop_a, drop_b, delta = [x.strip().replace("**", "") for x in last.strip("|").split("|")][1:4]
    row = f"| **mean drop vs own nominal** (5 active held-out cells) | {drop_a} | {drop_b} | {delta.replace('-', '−')} |"
    assert README.count(row) == 2, row
    lag = lambda r: f"{r['cells']['laggy']['success_rate']:.3f}"
    assert f"mean held-out drop {drop_a} → {drop_b}<br/>laggy cell {lag(a)} → {lag(b)}" in README


def test_key_points_match_runs():
    """Key points bullets: mean drop and the laggy cell of both policies, from the same runs."""
    from compare_gap import table
    a, b = (json.load(open(os.path.join(ROOT, "runs", f))) for f in ("gap_nominal.json", "gap_dr.json"))
    last = [x.strip().replace("**", "") for x in table(a, b).splitlines()[-1].strip("|").split("|")]
    text = " ".join(README.split())
    assert f"10 M more steps on the DR side.** {last[1]} → {last[2]} over five active held-out" in text
    r = lambda p, c: f"{p['cells'][c]['success_rate']:.3f}"
    assert (f"cost the nominal policy {r(a, 'nominal')} → {r(a, 'laggy')} and the DR policy "
            f"{r(b, 'nominal')} → {r(b, 'laggy')}") in text
    pg = json.load(open(os.path.join(ROOT, "runs", "push_gate_bound.json")))
    assert f"push plateaued at rolling {pg['push_peak']:.2f} against" in text
    assert f"crossed 0.6 at {pg['from_scratch_steps_to_lift'] / 1e6:.3f} M steps" in text
