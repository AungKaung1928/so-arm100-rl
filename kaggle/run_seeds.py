"""Trains and evaluates nom20, nom30 and dr30 for some training seeds (kaggle/PLAN.md). Continues where it stopped.

    python kaggle/run_seeds.py --seeds 1 2 --jobs 2 --out /kaggle/working/dr_seeds --budget-h 10.8

Leaves <out>/runs/<arm>_s<seed>/ (checkpoint, log, summary) and <out>/runs/gap_seeds_<arm>_s<seed>.json.
Exit code 0 = everything finished, 75 = time budget spent (run again with the same --out), 1 = a unit failed.
"""
import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ("nom20", "nom30", "dr30")
FLAGS = ["--task", "lift", "--no-curriculum", "--target-kl", "0.02", "--no-terminate-on-success", "--quiet", "--force"]


def units(seeds):
    """[(name, needs)]: every nom20 first, so that no slot waits; an evaluation needs its training."""
    out = [(f"train_nom20_s{s}", None) for s in seeds]
    out += [(f"train_{arm}_s{s}", f"train_nom20_s{s}") for s in seeds for arm in ARMS[1:]]
    return out + [(f"eval_{arm}_s{s}", f"train_{arm}_s{s}") for s in seeds for arm in ARMS]


def readable_checkpoint(run_dir):
    """The newest checkpoint that loads: a killed run can leave one half-written file, never two."""
    import torch
    paths = [os.path.join(run_dir, n) for n in ("ckpt.pt", "policy.pt")]
    for p in sorted((p for p in paths if os.path.exists(p)), key=os.path.getmtime, reverse=True):
        try:
            torch.load(p, map_location="cpu", weights_only=False)
            return p
        except Exception as e:      # noqa: BLE001
            print(f"cannot read {p}: {type(e).__name__}", flush=True)
    return None


def is_done(out, name):
    kind, arm, s = name.split("_")
    if kind == "eval":
        path = os.path.join(out, "runs", f"gap_seeds_{arm}_{s}.json")
    else:
        path = os.path.join(out, "runs", f"{arm}_{s}", "summary.json")
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return False
    return kind == "eval" or d["finished"]


def command(out, name, a):
    kind, arm, s = name.split("_")
    run = f"runs/{arm}_{s}"         # relative to --out, which is the working directory of every unit
    if kind == "eval":
        return [sys.executable, os.path.join(ROOT, "eval_gap.py"), "--ckpt", f"{run}/policy.pt", "--task", "lift",
                "--episodes", str(a.episodes), "--tag", f"seeds_{arm}_{s}"]
    train = [sys.executable, os.path.join(ROOT, "train.py")]
    ckpt = readable_checkpoint(os.path.join(out, run))
    if ckpt:
        return train + ["--resume", os.path.relpath(ckpt, out), "--quiet", "--force"]
    cmd = train + FLAGS + ["--seed", s[1:], "--out", run, "--dr", "full" if arm == "dr30" else "none",
                           "--total-steps", str(a.steps_nominal if arm == "nom20" else a.steps_finetune)]
    return cmd if arm == "nom20" else cmd + ["--init-from", f"runs/nom20_{s}/policy.pt"]


def settings(a):
    import mujoco
    import numpy
    import torch
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(ROOT, "requirements.txt")) as f:
        bench = [line.strip().rsplit("@", 1)[1] for line in f if line.startswith("so-arm100-sim")]
    return {"commit": commit, "so_arm100_sim_commit": bench[0], "seeds": a.seeds, "steps_nominal": a.steps_nominal,
            "steps_finetune": a.steps_finetune, "episodes": a.episodes, "python": platform.python_version(),
            "torch": torch.__version__, "mujoco": mujoco.__version__, "numpy": numpy.__version__}


def check_settings(out, new):
    path = os.path.join(out, "settings.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != new:
            raise SystemExit(f"{path} was written with other settings:\n{old}\n{new}")
    with open(path, "w") as f:
        json.dump(new, f, indent=1)


def run(a):
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    check_settings(out, settings(a))
    end = time.time() + a.budget_h * 3600
    todo = [u for u in units(a.seeds) if not is_done(out, u[0])]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MUJOCO_GL="disable")
    running, failed = {}, []
    say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    while (todo or running) and time.time() < end and not failed:
        for name, needs in list(todo):
            if len(running) < a.jobs and (needs is None or is_done(out, needs)):
                log = open(os.path.join(out, "runs", f"{name}.log"), "a")
                p = subprocess.Popen(command(out, name, a), cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                log.close()
                running[name] = (p, time.time())
                todo.remove((name, needs))
                say("start", name)
        time.sleep(a.poll)
        for name, (p, t0) in list(running.items()):
            if p.poll() is not None:
                del running[name]
                ok = p.returncode == 0 and is_done(out, name)
                say("done" if ok else f"FAILED ({p.returncode})", name, f"{(time.time() - t0) / 60:.1f} min")
                if not ok:
                    failed.append(name)
    for name, (p, _) in running.items():      # budget spent or a unit failed: checkpoints are at most 50 updates old
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        say("stopped", name)
    if failed:
        for name in failed:
            with open(os.path.join(out, "runs", f"{name}.log")) as f:
                print(f"--- {name}\n" + f.read()[-3000:], flush=True)
        return 1
    return 75 if todo or running else 0


def timing(a):
    """Env steps per second of 1, 2, 3 ... trainings at the same time, a.timing_steps each."""
    out, rows = os.path.abspath(a.out), []
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MUJOCO_GL="disable")
    for k in a.timing:
        t0 = time.time()
        names = [f"runs/timing_{k}_{i}" for i in range(k)]
        ps = [subprocess.Popen([sys.executable, os.path.join(ROOT, "train.py"), *FLAGS, "--seed", str(900 + i), "--out", n,
                                "--total-steps", str(a.timing_steps)], cwd=out, env=env) for i, n in enumerate(names)]
        assert [p.wait() for p in ps] == [0] * k
        each = []
        for n in names:
            with open(os.path.join(out, n, "summary.json")) as f:
                each.append(json.load(f)["env_steps_per_s_mean"])
        rows.append({"parallel": k, "each": each, "sum": sum(each), "wall_s": time.time() - t0})
        print(json.dumps(rows[-1]), flush=True)
    with open(os.path.join(out, "timing.json"), "w") as f:
        json.dump({"steps": a.timing_steps, "cores": os.cpu_count(), "rows": rows}, f, indent=1)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=2, help="units at the same time")
    p.add_argument("--budget-h", type=float, default=10.8)
    p.add_argument("--steps-nominal", type=int, default=20_000_000)
    p.add_argument("--steps-finetune", type=int, default=10_000_000)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--poll", type=float, default=5.0)
    p.add_argument("--timing", type=int, nargs="*", default=[], help="first time this many trainings at once, e.g. 1 2 3 4")
    p.add_argument("--timing-steps", type=int, default=204_800)
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse()
    os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
    if args.timing:
        timing(args)
    sys.exit(run(args))
