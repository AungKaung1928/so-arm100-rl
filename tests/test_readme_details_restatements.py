"""Numbers that docs/DETAILS.md states a second time in prose, or that no other README test read, against runs/*.json."""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = " ".join(open(os.path.join(ROOT, "docs", "DETAILS.md")).read().split())


def _run(name):
    with open(os.path.join(ROOT, "runs", name)) as f:
        return json.load(f)


T = _run("training_summary.json")
A, B = _run("gap_nominal.json"), _run("gap_dr.json")


def _r(run, cell):
    return f"{run['cells'][cell]['success_rate']:.3f}"


def test_evaluation_protocol_lines():
    for name in ("gap_nominal.json", "gap_dr.json", "gap_real.json", "gap_realfit_nominal.json", "gap_realfit_dr.json"):
        r = _run(name)
        assert (r["episodes"], r["seeds"]) == (100, 5), name
    assert "100 episodes × 5 evaluation seeds per cell" in TEXT and "Each cell is 100 episodes × 5 seeds" in TEXT
    assert "same 100 × 5 (`runs/gap_real.json`)" in TEXT and "`eval_gap.py --physics nominal real_fit`, same 100 × 5" in TEXT
    assert f"`runs/action_stats.json`, {_run('action_stats.json')['episodes']} episodes each)" in TEXT
    assert f"per-step `grasped` flag, {_run('lag_failmode.json')['episodes']} episodes per policy)" in TEXT


def test_gap_prose_restates_the_table():
    assert f"more than half its success ({_r(A, 'nominal')} → {_r(A, 'laggy')})" in TEXT
    assert f"a quarter ({_r(B, 'nominal')} → {_r(B, 'laggy')})" in TEXT
    gain = sorted(B["cells"][c]["success_rate"] - A["cells"][c]["success_rate"] for c in ("small", "dr"))
    span = f"{gain[0]:.2f}–{gain[1]:.2f}"
    assert f"in-range `dr` cell gained {span}." in TEXT and f"the in-range DR cell gain {span}." in TEXT
    from compare_gap import table
    last = [x.strip().replace("**", "") for x in table(A, B).splitlines()[-1].strip("|").split("|")]
    assert f"held-out drop ({last[1]} → {last[2]}), almost all of it on action latency" in TEXT


def test_corrected_cells_table():
    """The 2026-12-28 table: old and new rate of every cell with a changed cube, for the three policies."""
    for name, f in (("nominal-trained", "gap_nominal.json"), ("DR fine-tuned", "gap_dr.json"),
                    ("`--dr real` fine-tuned", "gap_real.json")):
        r = _run(f)
        row = " | ".join(f"{r[k][c]['success_rate']:.3f}" for c in ("heavy", "small", "dr")
                         for k in ("cells_before_2026-12-28", "cells"))
        assert f"| {name} | {row} |" in TEXT, row
    cost = max(r["cells"]["nominal"]["success_rate"] - r["cells"]["heavy"]["success_rate"] for r in (A, B))
    assert f"the mass shift cost either at most {cost:.3f}" in TEXT and f"costs either policy at most {cost:.3f}." in TEXT


def test_old_six_cell_mean_drop():
    """The figure printed until 2026-12-23 averaged the inert slippery cell in."""
    six = ("heavy", "slippery", "weak", "laggy", "noisy", "small")
    was = [{**r["cells"], **r["cells_before_2026-12-28"]} for r in (A, B)]
    old = [statistics.mean(w["nominal"]["success_rate"] - w[c]["success_rate"] for c in six) for w in was]
    assert f"(until 2026-12-23 this said {old[0]:.3f} → {old[1]:.3f} over six:" in TEXT


def test_dr_ab_first_four_seeds():
    d = _run("dr_ab.json")["cells"]["laggy"]["diff"]
    assert f"Seeds 0–3 alone gave {statistics.mean(d[:4]):+.3f} ± {statistics.stdev(d[:4]):.3f} with B ahead in every seed" in TEXT
    assert all(x > 0 for x in d[:4]) and all(x < 0 for x in d[4:])      # "seeds 4 and 5 both reversed it"


def test_curriculum_prose():
    c, pg = T["lift_cur_nominal"], _run("push_gate_bound.json")
    (step, src, dst, gate), = c["transitions"]
    assert (src, dst) == ("reach", "push")
    k = f"{step / 1e3:.0f} k steps"
    assert TEXT.count(f"Reach promoted at {k}") == 2 and f"it cleared reach at {k}" in TEXT
    share = f"{100 * (c['steps'] - step) / c['steps']:.1f}%"
    total = f"{c['steps'] / 1e6:.0f} M"
    assert f"against its {gate} gate so {share} of the {total} went to push" in TEXT
    assert f"so {share} of the budget went to push" in TEXT
    peak = f"{pg['push_peak']:.2f}"
    at = pg["first_step_push_at_gate"][f"{pg['push_peak']:.1f}"]
    assert f"rolling success peaked at {peak} (at {at / 1e6:.1f} M) against its {gate} gate" in TEXT
    assert f"(rolling success at most {peak} against the {gate} gate) for the rest of the {total}" in TEXT


def test_from_scratch_and_stalled_prose():
    pg, st = _run("push_gate_bound.json"), T["lift_scr_dr_stalled"]
    m = f"{pg['from_scratch_steps_to_lift'] / 1e6:.1f} M"
    assert f"scratch reaches lift ≥ 0.6 at {m} steps" in TEXT
    assert f"(rolling success ≤ {st['max_rolling_success']:.2f} through {st['last_step'] / 1e6:.1f} M) and was stopped" in TEXT
    s = T["lift_scr_nominal"]
    assert f"| from scratch | {pg['from_scratch_steps_to_lift'] / 1e6:.3f} M | {s['final_eval_success']:.2f} | 1 (seed 0) |" in TEXT
    r = T["lift_ft_real"]
    assert f"own {r['eval_episodes']}-episode eval stayed 0.70–1.00 throughout (final {r['final_eval_success']:.2f})" in TEXT


def test_throughput_prose():
    s, ft, o = T["lift_scr_nominal"], T["lift_ft_dr"], _run("onnx.json")
    c1, c2 = s["chunk_env_steps_per_s"]
    assert f"| training throughput, {s['num_envs']} workers |" in TEXT and f"training env-steps/s, {s['num_envs']} workers" in TEXT
    assert f"Treat {c1:,.0f} as the clean figure and {c2:,.0f} as what a shared machine gives" in TEXT
    assert (f"ended at {100 * s['saturation_fraction']:.0f} % for the nominal run and "
            f"{100 * ft['saturation_fraction']:.0f} % for the DR fine-tune") in TEXT
    assert (f"The DR fine-tune ran at {ft['env_steps_per_s_mean']:,.0f} env-steps/s mean, "
            f"{ft['steps'] / 1e6:.0f} M steps in {ft['wall_s'] / 60:.0f} min") in TEXT
    # chunk 2 of the 20 M run from its summary; chunk 1 (59 min) has no file, the total is their sum
    w = round(s["last_chunk_wall_s"] / 60)
    assert f"| 2 h 10 min | 59 + {w} min" in TEXT and f"| 2 h 10 min (59 + {w} min) |" in TEXT and 59 + w == 130
    us = o["latency"]["p50_ms"] * 1e3
    per_step_ms = 1e3 * s["num_envs"] / c1
    assert (f"At {us:.0f} µs a step the network is not the bottleneck anywhere in this stack: in training, "
            f"{s['num_envs']} workers at ~{round(c1, -1):,.0f} env-steps/s spend ~{per_step_ms:.1f} ms of one core per env step, "
            f"roughly {round(per_step_ms * 1e3 / us, -2):.0f} times the forward pass") in TEXT


def test_training_failure_stories_match_the_logs():
    """Failures 1 to 3 and their Key points lines, from the log facts kept in runs/training_summary.json."""
    k, h, st = T["lift_cur_nominal_nokl_aborted"], T["lift_scr_nominal_hover_aborted"], T["lift_scr_dr_stalled"]
    s0, s1 = k["sigma_first_last"]
    assert k["stage"] == "push"
    assert (f"By {k['last_step'] / 1e6:.2f} M steps it was still on `push` with rolling success {k['rolling_success']:.2f}, "
            f"clip fraction {k['clipfrac']:.2f}, approximate KL {k['approx_kl']:.2f} and the policy σ collapsed from {s0:.2f} to {s1:.3f}") in TEXT
    assert f"the clip fraction hit {k['clipfrac']:.2f}, approximate KL {k['approx_kl']:.2f} and σ collapsed {s0:.2f} → {s1:.3f}" in TEXT
    assert f"The run was stopped at {h['last_step'] / 1e6:.1f} M steps." in TEXT
    peak = f"peaked at {st['max_rolling_success']:.2f} at {st['peak_step'] / 1e6:.1f} M"
    assert f"Rolling success {peak} steps" in TEXT and f"{peak} under `--dr full`" in TEXT
    lo, hi = (f"{x:.0f}" for x in st["return_last_1000_updates"])
    assert f"its return sat at {lo}–{hi} over the last 1,000 updates" in TEXT and f"a return of {lo}–{hi} (nominal" in TEXT
    a, b = st["sigma_first_last"]
    assert f"σ had fallen from {a:.2f} to {b:.2f}" in TEXT
    n = f"exactly 0 for the last {st['trailing_zero_success_updates']:,} updates"
    assert TEXT.count(n) == 3
    r = round(T["lift_scr_nominal"]["rolling_return_at_1M"])
    assert f"(nominal was at {r} at 1 M)" in TEXT and f"(the nominal run was at {r} at 1 M)" in TEXT


def test_hover_story_matches_the_log_windows_and_the_probe():
    h, p = T["lift_scr_nominal_hover_aborted"], _run("hover_probe.json")
    succ, ret = h["window_mean_success"], h["window_mean_return"]
    assert len(succ) == len(ret) == (5.75 - 0.75) * 1e6 / h["window_steps"]
    assert (f"from 0.75 M to 5.75 M steps the mean success per {h['window_steps'] / 1e6} M steps stayed between {min(succ):.2f} and "
            f"{max(succ):.2f}, and the mean return went from {ret[0]:.0f} to {ret[-1]:.0f}.") in TEXT
    mean, noise, n = p["mean_action"], p["noise"], p["episodes"]
    span = f"{min(mean['peak_height_cm']):.1f}–{max(mean['peak_height_cm']):.1f} cm"
    assert (f"grasped for a median of {mean['grasped_steps_median']:.0f} of {p['steps']} steps and rose to {span}, just below the "
            f"{p['line_cm']:.1f} cm success height, in {mean['episodes_with_success']} of {n} episodes above it; "
            f"with noise on the action, in {noise['episodes_with_success']} of {n}.") in TEXT
    assert f"hover the cube at {span} under the {p['line_cm']:.1f} cm line ({mean['episodes_with_success']} of {n} probe episodes crossed)" in TEXT


def test_randomisation_ranges_and_cells_match_the_bench():
    from so_arm100_sim.dr import DRConfig, EVAL_PHYSICS as E
    d = DRConfig()
    x = lambda r: f"{r[0]:g}–{r[1]:g}×"
    assert d.damping == d.frictionloss
    assert (f"cube mass {x(d.cube_mass)}, sliding friction {x(d.cube_friction)}, servo gain {x(d.kp)}, joint damping and frictionloss "
            f"{x(d.frictionloss)}, cube half-extent {d.cube_size[0] * 1e3:.0f}–{d.cube_size[1] * 1e3:.0f} mm, "
            f"{d.latency[0]}–{d.latency[1]} steps of action latency") in TEXT
    assert f"joint frictionloss widened to {x(DRConfig.real_informed().frictionloss)}, so it covers" in TEXT
    c = DRConfig.real_centred()
    assert f"kp {x(c.kp)}, frictionloss {x(c.frictionloss)}, the p10–p90 band" in TEXT
    for row in (f"heavy (mass {E['heavy']['cube_mass']:g}×)", f"slippery (friction {E['slippery']['cube_friction']:g}×, inert)",
                f"weak (kp {E['weak']['kp']:g}×)", f"laggy ({E['laggy']['latency']} steps)", f"small ({2e3 * E['small']['cube_size']:.0f} mm wide)",
                f"noisy ({E['noisy']['obs_noise_q'] / d.obs_noise_q:.0f}× obs noise)"):
        assert TEXT.count(f"| {row} |") >= 2, row
    f = E["real_fit"]
    assert f"(`real_fit`: kp {f['kp']}×, joint frictionloss {f['frictionloss']}×" in TEXT


def test_correction_line_of_the_mean_drop():
    was = {**A["cells"], **A["cells_before_2026-12-28"]}
    drop = lambda c: statistics.mean(c["nominal"]["success_rate"] - c[k]["success_rate"] for k in ("heavy", "weak", "laggy", "noisy", "small"))
    assert (f"The mean drop of the nominal-trained policy was given as {drop(was):.3f} and is {drop(A['cells']):.3f}; "
            f"the fine-tuned one stays at {drop(B['cells']):.3f}.") in TEXT


def test_dr_seeds_restatements():
    """Results table, key points and the notes under the 4-seed table, which repeat numbers of other tables."""
    d = _run("dr_seeds.json")
    n, ctrl, dr = len(d["train_seeds"]), d["drop"]["nom30"]["mean"], d["drop"]["dr30"]["mean"]
    assert f"{n} training seeds: {ctrl:.3f} for the control, {dr:.3f} with DR" in TEXT
    diff = d["G_drop_nom30_minus_dr30"]["per_seed"]
    learned = [i for i, x in enumerate(d["cells"]["nom20"]["nominal"]["per_seed"]) if x > 0]
    (never,) = set(range(n)) - set(learned)
    assert f"With {n} seeds only a large effect can be seen" in TEXT
    zero = {d["cells"][a]["nominal"]["per_seed"][never] for a in d["cells"]}
    assert zero == {0.0} and f"Training seed {d['train_seeds'][never]} never learned the lift (success 0.000 on nominal" in TEXT
    assert (f"in the {len(learned)} training seeds that learned the lift, the drop is smaller with DR every time "
            f"(by {', '.join(f'{diff[i]:.3f}' for i in learned)})") in TEXT and all(diff[i] > 0 for i in learned)
    assert f"The seed that did not learn adds a difference of {diff[never]:.3f}" in TEXT


def test_seed_0_drop_restatements():
    from compare_gap import table
    last = [x.strip().replace("**", "") for x in table(A, B).splitlines()[-1].strip("|").split("|")]
    cells = "5 active held-out cells, training seed 0 only"
    assert f"| nominal-trained policy | mean drop vs own nominal | {last[1]} | {cells} |" in TEXT
    assert f"| DR fine-tuned policy (+10 M steps) | mean drop vs own nominal | {last[2]} | {cells} |" in TEXT
    assert f"The old headline, {last[1]} → {last[2]}, was training seed 0." in TEXT


def test_settings_of_the_ab_runs():
    from so_arm100_sim.dr import DRConfig
    c, lag = DRConfig.real_both(), DRConfig.real_centred_lag()
    assert f"(`DRConfig.real_both()`: kp {c.kp[0]}–{c.kp[1]}×, frictionloss {c.frictionloss[0]}–{c.frictionloss[1]}×" in TEXT
    assert f"`latency=({lag.latency[0]}, {lag.latency[1]})`" in TEXT
    soft = _run("gap_lagsoft_centred_s0.json")
    assert "servo (kp 0.71×, frictionloss 2.5×; `tools/lag_servo.py`" in TEXT and soft
    centre = [sum(DRConfig.real_centred().kp) / 2, sum(DRConfig.real_centred().frictionloss) / 2]
    assert [f"{centre[0]:.2f}", f"{centre[1]:.1f}"] == ["0.71", "2.5"]


def test_stuck_curriculum_row_and_the_withdrawn_gate():
    with open(os.path.join(ROOT, "runs", "lift_cur_nominal", "summary.json")) as f:
        s = json.load(f)
    assert s["final_stage"] == "push" and f"| {s['final_eval_success']:.2f} on push; lift never started | 1 (seed 0) |" in TEXT
    wall = T["lift_scr_nominal"]["last_chunk_wall_s"] / 60
    assert f"its run summary gives {wall:.1f})" in TEXT


def test_hover_reward_arithmetic():
    """Failure 2: what a step pays while grasped, above the success line and at the height where the policy hovered."""
    from so_arm100_sim.env import LIFT_HEIGHT, REWARD_WEIGHTS as w
    most = w["grasp"] + w["height"]
    assert f"per-step shaping reward while grasped is up to +{most:.2f}" in TEXT
    assert f"{most:.2f} / (1 − γ) for a +{w['success']:.0f} bonus" in TEXT
    below = w["grasp"] + w["height"] * 0.049 / LIFT_HEIGHT       # 4.9 cm, the top of the hover range in the text
    assert f"{most + w['success']:.2f}/step against {below:.2f} below" in TEXT
