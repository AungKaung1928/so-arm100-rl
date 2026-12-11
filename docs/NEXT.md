# Next experiment: randomise action delay

## Why this one
At seeds 0-5 (`runs/dr_ab.json`) the only cell where DR centred on the real fit (arm B) leads default DR (arm A) is `laggy`, 3 control steps of delay, one step beyond the training DR (`latency=(0, 2)`, so-arm100-sim `dr.py`): +0.122 ± 0.188, B ahead in 4 of 6 seeds, paired t 1.59 < 2.57: a lead inside the spread. On `nominal` and `real_fit` the arms tie.
Widening kp/friction further is not the next step: arm C (`--dr both`, 3 seeds, `runs/dr_ab_both.json`) is worse than A on `nominal` by 0.094 ± 0.050.

**Result (2026-12-11, seeds 0–2, `docs/DETAILS.md` arm D):** D is behind B on every cell in every seed; training on 0–4 step delay did not raise `laggy` success. Seeds 3–5 not trained (rule below cannot be met).

So the open question is delay, not servo gains. Test it directly: arm D = centred ranges + `latency=(0, 4)`, which covers the `laggy` cell. If D closes the `laggy` gap for both arms' baselines, delay coverage is the lever and centring is secondary.

Limit: the 3-step value is a held-out eval cell (`EVAL_PHYSICS["laggy"]`), not a delay measured on the real SO-100. The public teleop data has no command-to-motion timestamps fine enough to fit one (see so-arm100-sim `runs/real2sim_identifiability.json` for what it does identify).

## What changes
1. so-arm100-sim: `DRConfig.real_centred_lag()` = `real_centred()` with `latency=(0, 4)`. Test: sampled latencies cover 0-4.
2. train.py: `--dr centred_lag`; pin the sim commit in requirements.txt.
3. Same recipe as the A/B: 3 M env steps, init from `runs/lift_scr_nominal/policy.pt`, same seeds 0-5, cells `nominal real_fit laggy weak`, `dr_ab.py --b centred_lag`.

## Command
```
SEEDS="0 1 2" ARMS="centred_lag" CELLS="nominal real_fit laggy weak" tools/dr_ab.sh
python dr_ab.py --b centred_lag
```
`dr_ab.py --b` pairs the arm with `full` (arm A), so D − A sits next to the existing B − A on the same seeds.

## Cost (measured 2026-12-07 on this laptop, 8 envs, 1 thread each, under the 30 min on / 10 min off duty cycle)
- Training: 1,577-1,630 env steps/s (`runs/ab_full_s5`, `runs/ab_centred_s4` log.jsonl means) → 3 M steps ≈ 31-32 min compute, ≈ 42 min wall per arm-seed.
- 3-hour heavy cap per night → 3 seeds of arm D in one night, 6 seeds in two.
- Decision rule fixed before running: D helps on `laggy` only if the paired D − A difference has t above 2.57 (5 df, p 0.05, 6 seeds) and exceeds B − A. Inside the spread = no claim.
