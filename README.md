# so-arm100-rl

[![ci](https://github.com/AungKaung1928/so-arm100-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/so-arm100-rl/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](.github/workflows/ci.yml)

PPO for the SO-ARM100 lift task on [so-arm100-sim](https://github.com/AungKaung1928/so-arm100-sim), CPU only, scored on physics it never trained on. Over 4 training seeds, no effect of a domain-randomised fine-tune on the mean held-out drop is shown, compared with the same amount of extra training on nominal physics (0.108 without, 0.050 with). DR centred on servo fits to real-arm recordings ([limit of those fits](docs/DETAILS.md)) leads under 3-step lag in 4 of 6 seeds, +0.122 ± 0.188: a lead smaller than its spread, not a shown effect.

<img src="docs/media/dr_ab.png" width="720" alt="DR A/B over 6 training seeds: lift success per seed for --dr full and --dr centred on nominal, real_fit and laggy physics. The arms tie on nominal and real_fit; on laggy centred is ahead in 4 of 6 seeds, +0.122 ± 0.188.">

| method | metric | value | condition |
|---|---|---|---|
| PPO, lift from scratch, nominal | steps to lift ≥ 0.6 (rolling 100) | 0.996 M | seed 0; final eval 1.00 over 20 episodes |
| PPO, curriculum reach → push → lift | steps to lift ≥ 0.6 | not reached in 20 M | stuck on push; 0.45 on push, lift never started |
| nominal-trained policy, 30 M steps (control) | mean drop vs own nominal | 0.108 (-0.010 to 0.226) | 4 training seeds, 95 % interval, Kaggle CPU |
| DR fine-tuned policy, 30 M steps | mean drop vs own nominal | 0.050 (-0.009 to 0.109) | 4 training seeds, 95 % interval, Kaggle CPU |
| ONNX export (DR fine-tune) | 1-thread latency p50 / p99 | 0.008 / 0.015 ms | n = 2000; max \|torch − onnx\| 2.1e-6; 298 kB / 73,990 parameters |

The control had the same 10 M extra steps on nominal physics. Compared with the control, DR changes the mean drop by -0.058 (-0.127 to +0.010) and the mean held-out success by +0.061 (-0.005 to +0.128) (95 % intervals over training seeds). The rule was written [before the runs](kaggle/PLAN.md#decision-rule). With 4 seeds only a large effect can be seen, so this does not mean that DR has no effect. Training seed 2 never learned the lift (success 0.000 on nominal physics in all three policies) and stays in every average. A policy that never lifts has no success to lose, so its drop is about 0 with and without DR. Trained and evaluated on Kaggle CPU sessions; every other number here comes from a laptop CPU. [All seeds and cells](docs/DETAILS.md#the-dr-fine-tune-over-4-training-seeds).

Until 2026-12-29 this page said that the fine-tune halves the drop, 0.152 → 0.067. That was one training run, and its fine-tuned policy had 10 M more training steps than the policy it was compared with. Most of that gain was one cell, `laggy`: 0.458 → 0.760 success. A shorter fine-tune (3 M steps) with six training seeds gives 0.388 to 0.714 on `laggy`, mean 0.559, above 0.458 in 5 of 6. Before 2026-12-23 the mean drop was given as 0.120 → 0.056 over 6 cells, but the `slippery` cell has no effect in this simulator and only diluted the average.

Correction 2026-12-28: the bench kept old contact fields when it changed the cube's mass or size. The `heavy`, `small` and `dr` cells were evaluated again: that one nominal policy's mean drop was given as 0.144, now 0.152. The `--dr` policies of the laptop runs were trained on the old fields and not trained again; the 4-seed policies use the corrected bench ([details](docs/DETAILS.md)).

The arm's servo, fitted again to real recordings, is much softer than the simulator's default: its stiffness (kp) is 0.27× or 0.42×, and training only varied it from 0.6× to 1.4×. In simulation, six policies fine-tuned with randomised physics still lift the cube: 0.962 and 0.961, against 0.962 with the default servo. This is not thanks to the randomisation: the one policy they all started from, trained without it, scores 0.988 and 0.998. The gripper kept its default servo ([table and limits](docs/DETAILS.md)).

The curriculum never reached lift, DR from scratch stalled, and every number is one simulated arm, not hardware. Per-cell tables, the DR A/B and what failed: [docs/DETAILS.md](docs/DETAILS.md). Walkthrough: https://aungkaung1928.github.io/projects/so-arm100.html

## Quick start

Linux, Python 3.11+ (onnxruntime 1.30 has no 3.10 wheel; Ubuntu: the `python3-venv` package), CPU only.

```bash
git clone <this repo URL>
cd so-arm100-rl
python3 -m venv .venv && . .venv/bin/activate                       # first time only
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu   # first time only
pip install -r requirements.txt && pip install -e .                 # first time only, pulls the bench at a pinned commit
python -m pytest tests         # 114 passed, 1 skipped (plot test needs matplotlib) in ~80 s: README numbers vs runs/*.json, env and PPO tests
```

Training, evaluation, ONNX export and Docker: [docs/DETAILS.md#reproducing](docs/DETAILS.md#reproducing).

## How it works

1. `train.py`: PPO, 8 forked MuJoCo processes with one thread each; `--dr none | full | real | centred | both` picks the randomisation ranges.
2. `eval_gap.py` / `compare_gap.py`: 100 episodes × 5 seeds per held-out physics cell (heavy, weak, laggy, noisy, small). Limit: `noisy` adds noise to the joint angles and to the cube and target positions only; the policy still gets the exact hand position, joint speeds and jaw gap, which a real arm would not.
3. `dr_ab.py`: pairs DR arms by training seed and reports mean ± sd of the difference.
4. `kaggle/run_seeds.py` / `kaggle/merge_seeds.py`: the 4-seed comparison and its decision rule.

## License

MIT, see LICENSE.
