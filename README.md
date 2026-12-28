# so-arm100-rl

[![ci](https://github.com/AungKaung1928/so-arm100-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/AungKaung1928/so-arm100-rl/actions/workflows/ci.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](.github/workflows/ci.yml)

PPO for the SO-ARM100 lift task on [so-arm100-sim](https://github.com/AungKaung1928/so-arm100-sim), CPU only, scored on physics it never trained on: in one training run a domain-randomised fine-tune halves the mean held-out drop (0.152 → 0.067, most of it from the 3-step lag cell), and DR centred on real-arm fits leads under 3-step lag in 4 of 6 seeds, +0.122 ± 0.188: a lead smaller than its spread, not a shown effect.

<img src="docs/media/dr_ab.png" width="720" alt="DR A/B over 6 training seeds: lift success per seed for --dr full and --dr centred on nominal, real_fit and laggy physics. The arms tie on nominal and real_fit; on laggy centred is ahead in 4 of 6 seeds, +0.122 ± 0.188.">

| method | metric | value | condition |
|---|---|---|---|
| PPO, lift from scratch, nominal | steps to lift ≥ 0.6 (rolling 100) | 0.996 M | seed 0; final eval 1.00 over 20 episodes |
| PPO, curriculum reach → push → lift | steps to lift ≥ 0.6 | not reached in 20 M | stuck on push; 0.45 on push, lift never started |
| nominal-trained policy | mean drop vs own nominal | 0.152 | 5 active held-out cells |
| DR fine-tuned policy (+10 M steps) | mean drop vs own nominal | 0.067 | 5 active held-out cells |
| ONNX export (DR fine-tune) | 1-thread latency p50 / p99 | 0.008 / 0.015 ms | n = 2000; max \|torch − onnx\| 2.1e-6; 298 kB / 73,990 parameters |

Most of that gain is one cell, `laggy`: 0.458 → 0.760 success. Correction 2026-12-23: the mean drop was given as 0.120 → 0.056 over 6 cells, but the `slippery` cell has no effect in this simulator and only diluted the average.

Correction 2026-12-24: the first sentence did not say that this is one training seed per policy, or that the fine-tuned policy had 10 M more training steps. A shorter fine-tune (3 M steps) with six training seeds gives 0.388 to 0.714 on `laggy`, mean 0.559, above 0.458 in 5 of 6. That supports a gain on `laggy`; the halving itself was measured once.

Correction 2026-12-28: the bench kept old contact fields when it changed the cube's mass or size. The `heavy`, `small` and `dr` cells were evaluated again: the nominal policy's mean drop was given as 0.144, now 0.152. The `--dr` policies were trained on the old fields and not trained again ([details](docs/DETAILS.md)).

The curriculum never reached lift, DR from scratch stalled, and every number is one simulated arm, not hardware. Per-cell tables, the DR A/B and what failed: [docs/DETAILS.md](docs/DETAILS.md). Walkthrough: https://aungkaung1928.github.io/projects/so-arm100.html

## Quick start

Linux, Python 3.11+ (onnxruntime 1.30 has no 3.10 wheel; Ubuntu: the `python3-venv` package), CPU only.

```bash
git clone <this repo URL>
cd so-arm100-rl
python3 -m venv .venv && . .venv/bin/activate                       # first time only
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu   # first time only
pip install -r requirements.txt && pip install -e .                 # first time only, pulls the bench at a pinned commit
python -m pytest tests         # 86 passed, 1 skipped (plot test needs matplotlib) in ~80 s: README numbers vs runs/*.json, env and PPO tests
```

Training, evaluation, ONNX export and Docker: [docs/DETAILS.md#reproducing](docs/DETAILS.md#reproducing).

## How it works

1. `train.py`: PPO, 8 forked MuJoCo processes with one thread each; `--dr none | full | real | centred | both` picks the randomisation ranges.
2. `eval_gap.py` / `compare_gap.py`: 100 episodes × 5 seeds per held-out physics cell (heavy, weak, laggy, noisy, small).
3. `dr_ab.py`: pairs DR arms by training seed and reports mean ± sd of the difference.

## License

MIT, see LICENSE.
