"""Do the DR lift policies survive the servo refitted to real SO-100 recordings?

Scores runs/ab_full_s{0..5} (`--dr full`, trained before the refit existed) with the five arm joints carrying a complete
fitted servo: kp, velocity gain, armature, frictionloss and passive damping. The gripper keeps the default. The policy
they were fine-tuned from (runs/lift_scr_nominal, no DR) is scored on the same servos. `nominal` is
scored for seed 0 only, as a check: it must give the stored per-seed rates of runs/gap_ab_full_s0.json.

    python tools/servo_transfer.py      # writes runs/servo_transfer.json, about 3 min on one core

Needs the policies (runs/*/policy.pt, not in git: train.py, then tools/dr_ab.sh) and so-arm100-sim (scored with aa89b36).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "1")
from so_arm100_sim import real_replay                               # noqa: E402
from so_arm100_sim.evaluate import evaluate, provenance, save_json   # noqa: E402
from so_arm100_rl.ppo import FrozenPolicy                           # noqa: E402

# so-arm100-sim runs/zero_offsets_fit.json, cells["<dataset>, <offsets>"]["fit"]["fitted"]
SERVOS = {
    "pickplace, middle": {"kp": 20.9461, "dampratio": 0.0567, "armature": 0.041, "frictionloss": 0.1602, "damping": 1.6536},
    "stacking, rest": {"kp": 13.387, "dampratio": 0.4417, "armature": 0.0315, "frictionloss": 0.1232, "damping": 0.57},
}
N = 5                                                                # arm joints, gripper excluded


def set_servo(env, servo):
    """Make the fitted servo this env's nominal one, so every reset applies it."""
    fit, model, nominal = real_replay.build(real_replay.Params(**servo)), env.model, env.physics.nominal
    dofs = env.physics.dofs[:N]
    nominal["gainprm0"][:N] = fit.actuator_gainprm[:N, 0]
    nominal["biasprm1"][:N] = fit.actuator_biasprm[:N, 1]
    nominal["dof_damping"][:N] = fit.dof_damping[:N]
    nominal["dof_frictionloss"][:N] = fit.dof_frictionloss[:N]
    model.actuator_biasprm[:N, 2] = fit.actuator_biasprm[:N, 2]      # Physics.apply leaves these two alone
    model.dof_armature[dofs] = fit.dof_armature[:N]


def score(run, servo):
    policy = FrozenPolicy.from_checkpoint(os.path.join(ROOT, "runs", run, "policy.pt"))

    def factory(env):
        if servo:
            set_servo(env, servo)
        return policy
    return evaluate(factory, "lift:red", physics="nominal", n_episodes=100, seeds=tuple(range(5)),
                    env_kwargs={"obs_mode": "state", "action_mode": "delta"})


def main():
    cells = {"nominal, s0": score("ab_full_s0", None)}
    stored = json.load(open(os.path.join(ROOT, "runs/gap_ab_full_s0.json")))["cells"]["nominal"]["per_seed"]
    if cells["nominal, s0"]["per_seed"] != stored:
        raise SystemExit("nominal does not reproduce runs/gap_ab_full_s0.json")
    for name, servo in SERVOS.items():
        for seed in range(6):
            r = cells[f"{name}, s{seed}"] = score(f"ab_full_s{seed}", servo)
            r["physics"] = name
            print(f"{name}, seed {seed}: {r['success_rate']:.3f}", flush=True)
        r = cells[f"{name}, no DR"] = score("lift_scr_nominal", servo)       # the policy all six were fine-tuned from
        r["physics"] = name
        print(f"{name}, without DR: {r['success_rate']:.3f}", flush=True)
    save_json(os.path.join(ROOT, "runs/servo_transfer.json"), {"servos": SERVOS, "cells": cells, **provenance()})


if __name__ == "__main__":
    main()
