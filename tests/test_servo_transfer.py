"""The refitted-servo table and sentence come from runs/servo_transfer.json; set_servo survives a reset."""
import json
import os
import statistics
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = json.load(open(os.path.join(ROOT, "runs", "servo_transfer.json")))
T_975_DF5 = 2.570582


def test_table_and_readme_sentence():
    details, readme = (open(os.path.join(ROOT, f)).read() for f in ("docs/DETAILS.md", "README.md"))
    nominal = [json.load(open(os.path.join(ROOT, f"runs/gap_ab_full_s{s}.json")))["cells"]["nominal"]["success_rate"]
               for s in range(6)]
    parent = {"nominal": f"{json.load(open(os.path.join(ROOT, 'runs/gap_nominal.json')))['cells']['nominal']['success_rate']:.3f}"}
    per_seed = lambda v: " / ".join(f"{x:.3f}" for x in v)       # noqa: E731
    assert f"| nominal | 1.00× | {statistics.mean(nominal):.3f} | {per_seed(nominal)} | | {parent['nominal']} |" in details
    weak = [json.load(open(os.path.join(ROOT, f"runs/gap_{'abx' if s < 4 else 'ab'}_full_s{s}.json")))["cells"]["weak"]["success_rate"]
            for s in range(6)]
    assert f"already had a mean of {statistics.mean(weak):.3f}" in details
    means = {}
    for name, servo in RUN["servos"].items():
        rates = [RUN["cells"][f"{name}, s{s}"]["success_rate"] for s in range(6)]
        drop = [a - b for a, b in zip(nominal, rates)]
        mean, half = statistics.mean(drop), T_975_DF5 * statistics.stdev(drop) / 6 ** 0.5
        parent[name] = f"{RUN['cells'][f'{name}, no DR']['success_rate']:.3f}"
        means[name] = f"{statistics.mean(rates):.3f}"
        label = name.replace("pickplace", "pick-place").replace(", ", ", `") + "` offsets"
        assert (f"| {label} | {servo['kp'] / 50:.2f}× | {means[name]} | {per_seed(rates)} "
                f"| {mean:+.3f} ({mean - half:+.3f} to {mean + half:+.3f}) | {parent[name]} |") in details
        assert mean + half < 0.05 and servo["kp"] / 50 < 0.6
    assert (f"{means['stacking, rest']} and {means['pickplace, middle']}, against {statistics.mean(nominal):.3f} "
            "with the default servo.") in readme
    assert f"without it, scores {parent['stacking, rest']} and {parent['pickplace, middle']}" in readme


def test_servo_stays_after_reset():
    replay = pytest.importorskip("so_arm100_sim.real_replay")
    from so_arm100_sim.env import ArmEnv
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from servo_transfer import N, SERVOS, set_servo
    assert SERVOS == RUN["servos"]
    for servo in SERVOS.values():
        env, fit = ArmEnv("lift:red", seed=0, obs_mode="state", action_mode="delta"), replay.build(replay.Params(**servo))
        set_servo(env, servo)
        env.reset(seed=1)
        m, dofs = env.model, env.physics.dofs[:N]
        assert np.allclose(m.actuator_gainprm[:N, 0], servo["kp"]) and np.allclose(m.actuator_gainprm[N, 0], 50)
        assert np.allclose(m.actuator_biasprm[:N, :3], fit.actuator_biasprm[:N, :3])
        for field in ("dof_damping", "dof_frictionloss", "dof_armature"):
            assert np.allclose(getattr(m, field)[dofs], getattr(fit, field)[:N]), field
        env.close()
