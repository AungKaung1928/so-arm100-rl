# so-arm100-rl: full write-up

The short version is the [README](../README.md). The tests in `tests/test_readme_*.py` check the numbers here against `runs/*.json`.

## At a glance

Measured on 2026-09-24, one training seed (seed 0), lift task, 20 M steps per run. The DR fine-tune has since been repeated over
4 training seeds with a control of the same length: [result](#the-dr-fine-tune-over-4-training-seeds).

```mermaid
flowchart LR
    subgraph CUR["Curriculum run, nominal physics, 20 M steps"]
        direction LR
        R["reach<br/>gate 0.8<br/>cleared at 54 k steps"] --> P["push<br/>gate 0.8<br/>rolling success peaked 0.60 at 17.2 M<br/>99.7% of the budget spent here"] -. "never promoted" .-> L["lift<br/>gate 0.6<br/>never trained"]
    end
    subgraph SCR["lift from scratch, --no-curriculum"]
        direction LR
        N["nominal physics<br/>lift ≥ 0.6 at 0.996 M steps<br/>final eval 1.00 (20 episodes)"] -- "--init-from, +10 M steps under --dr full" --> FT["DR fine-tune<br/>mean held-out drop 0.152 → 0.067<br/>laggy cell 0.458 → 0.760"]
        D["DR from scratch<br/>rolling success peaked 0.09 at 2.7 M<br/>exactly 0 for the last 1,345 updates, stopped at 4.89 M"]
    end
    style L stroke-dasharray: 5 5
    style D stroke-dasharray: 5 5
```

Held-out gap of the seed 0 policies, `compare_gap.py`, 100 episodes × 5 evaluation seeds per cell, ± is the sd over seeds:

| physics | nominal-trained | DR fine-tuned | delta |
|---|---|---|---|
| nominal | 0.998 ± 0.004 | 0.998 ± 0.004 | +0.000 |
| heavy (mass 3×) | 0.986 ± 0.005 | 0.982 ± 0.011 | −0.004 |
| slippery (friction 0.3×, inert) | 0.998 ± 0.004 | 0.998 ± 0.004 | +0.000 |
| weak (kp 0.45×) | 0.982 ± 0.013 | 1.000 ± 0.000 | +0.018 |
| laggy (3 steps) | 0.458 ± 0.052 | 0.760 ± 0.030 | **+0.302** |
| noisy (3× obs noise) | 0.956 ± 0.017 | 0.948 ± 0.024 | −0.008 |
| small (18 mm wide) | 0.848 ± 0.030 | 0.966 ± 0.027 | +0.118 |
| dr (in-range) | 0.874 ± 0.019 | 0.972 ± 0.013 | +0.098 |
| **mean drop vs own nominal** (5 active held-out cells) | 0.152 | 0.067 | −0.085 |

Correction 2026-12-28: the `heavy`, `small` and `dr` cells were evaluated again with so-arm100-sim 23fd08a. Before that,
changing the cube's mass or size in the bench left MuJoCo's stored contact fields at the nominal cube's values. Same
policies, seeds and episodes; the unaffected control cell came out identical seed by seed for all 11 policies.

| success, before and now | heavy | now | small | now | dr | now |
|---|---|---|---|---|---|---|
| nominal-trained | 0.998 | 0.986 | 0.878 | 0.848 | 0.888 | 0.874 |
| DR fine-tuned | 0.988 | 0.982 | 0.960 | 0.966 | 0.958 | 0.972 |
| `--dr real` fine-tuned | 0.924 | 0.882 | 0.792 | 0.788 | 0.876 | 0.906 |

The mean drop of the nominal-trained policy was given as 0.144 and is 0.152; the fine-tuned one stays at 0.067.
**Every policy trained with `--dr` was trained on the old contact fields and is evaluated on the corrected ones.** None was
trained again, so the effect on training is not measured. To repeat a training run as it was, install
so-arm100-sim 87d6413.

Evaluation scenes seen in training (found 2026-12-31): worker i of training seed 0 starts its first episode on the scene of
evaluation seed 0, episode i. So 8 of the 500 evaluation scenes were also training scenes of the seed 0 policy on nominal
physics, and with it of every policy fine-tuned from it. Without these 8 scenes the mean drops stay 0.152 and 0.067, the
`laggy` cell is 0.461 and 0.758 instead of 0.458 and 0.760, and none of the 133 success rates checked moves by more than 0.005
(all `runs/gap_*.json` of these policies except `gap_lagsoft_*`). The policies of training seeds 1 to 4 below share no start
seed with the evaluation.

Correction 2026-12-31: `real_fit` and the `real`, `centred` and `both` ranges are stated settings, not a servo measured on a
real arm. They come from so-arm100-sim's fit to real recordings, and that fit's joint zero offsets do not match the arm pose
in the videos of those recordings. With likelier offsets, new fits give a lower kp (0.42× on the pick-place
data, against the 0.78× used here). Every success rate below stays, because it was measured at the stated setting.

Scored with the refitted servo, 2026-12-31 (`tools/servo_transfer.py` → `runs/servo_transfer.json`, 100 × 5 per policy, bench
so-arm100-sim aa89b36). The six `--dr full` policies of the A/B below were trained before the refit. Here the five arm joints carry
the whole fitted servo: kp (stiffness), velocity gain, armature, frictionloss and damping. kp is below the 0.6–1.4× of the
training range; frictionloss (1.6× and 1.2×) is inside its range. Lift success:

| servo | kp | mean of 6 training seeds | per training seed | drop against nominal (95 % interval) | trained without DR (1 seed) |
|---|---|---|---|---|---|
| nominal | 1.00× | 0.962 | 0.994 / 0.980 / 0.894 / 0.926 / 0.988 / 0.988 | | 0.998 |
| pick-place, `middle` offsets | 0.42× | 0.961 | 1.000 / 0.988 / 0.890 / 0.920 / 0.994 / 0.976 | +0.000 (-0.008 to +0.009) | 0.998 |
| stacking, `rest` offsets | 0.27× | 0.962 | 0.986 / 0.984 / 0.950 / 0.898 / 0.998 / 0.958 | -0.001 (-0.034 to +0.033) | 0.988 |

- By the rule written before the full run (upper end of the interval below 0.05), the mean loss is below 0.05 with both servos. A
  loss of up to 0.033 is not excluded for the stacking servo.
- **This is not an effect of DR.** The last column is the policy the six were fine-tuned from, trained on nominal physics only. It
  keeps its rate too. It was added after the six were scored, on a reviewer's question. What the table shows is that this lift
  hardly depends on the arm servo, with these policies.
- kp 0.42× is close to `weak` (0.45×), where the same six policies already had a mean of 0.959. New here are 0.27× and the complete
  servo.
- Limits: all seven policies come from one lift policy trained from scratch, so the interval covers the fine-tune only, not how
  another training from scratch would do. Simulation only and one task. The gripper keeps the default servo, so the grip is not weakened. Cube friction and mass,
  latency and sensor noise are nominal. The servo was fitted to recordings of an arm, not measured under load. The policies see the
  joint angles and add small steps to the last commanded target, so they may correct a soft servo's sag; a policy that commands
  absolute joint targets was not tested.

Servo setting from a fit to real SO-100 recordings (`real_fit`: kp 0.78×, joint frictionloss 2.5×, from
so-arm100-sim's real2sim fit; needs so-arm100-sim a6f1691 or later, the pinned v0.1.0 does not
have the cell). Added 2026-11-20, `eval_gap.py --physics nominal real_fit`, same 100 × 5:
nominal-trained 0.996 ± 0.005, DR fine-tuned 0.992 ± 0.013 (`runs/gap_realfit_{nominal,dr}.json`;
the nominal cells reproduce 0.998 exactly). This servo setting costs these lift policies at
most 0.006, far less than latency (`laggy`). It does not say what a real servo would cost.

`--dr real` trains with `DRConfig.real_informed()` (so-arm100-sim f0e0fda or later): the full
DR ranges with joint frictionloss widened to 0.5–3.5×, so it covers every per-episode real fit.
Trained 2026-11-21 with the same recipe as the DR fine-tune (init from the nominal lift policy,
seed 0, 10 M steps, target-kl 0.02; the only config difference is `dr: real`), then
`eval_gap.py --tag real`, same 100 × 5 (`runs/gap_real.json`):

| physics | DR fine-tuned | `--dr real` fine-tuned | delta |
|---|---|---|---|
| nominal | 0.998 ± 0.004 | 0.914 ± 0.027 | −0.084 |
| heavy (mass 3×) | 0.982 ± 0.011 | 0.882 ± 0.028 | −0.100 |
| slippery | 0.998 ± 0.004 | 0.914 ± 0.027 | −0.084 |
| weak | 1.000 ± 0.000 | 0.960 ± 0.019 | −0.040 |
| laggy | 0.760 ± 0.030 | 0.506 ± 0.060 | −0.254 |
| noisy | 0.948 ± 0.024 | 0.938 ± 0.013 | −0.010 |
| small | 0.966 ± 0.027 | 0.788 ± 0.058 | −0.178 |
| real_fit | 0.992 ± 0.013 | 0.930 ± 0.033 | −0.062 |
| dr (default ranges) | 0.972 ± 0.013 | 0.906 ± 0.021 | −0.066 |

Widening friction to cover the real fits made this policy worse on every cell, including
`real_fit`, which is now inside its training range. One training seed each, so a training-seed
effect is not ruled out; the training curve's own 20-episode eval stayed 0.70–1.00 throughout
(final 0.95). Result kept as measured; the default DR fine-tune stays the headline policy.

DR A/B: `tools/dr_ab.sh` fine-tunes the nominal policy twice per training seed with the same
recipe, arm A under `--dr full` and arm B under `--dr centred` (`DRConfig.real_centred()`:
kp 0.65–0.77×, frictionloss 2.2–2.8×, the p10–p90 band of the per-episode real fits on one
pick-place dataset, which a second SO-100 dataset's fitted kp falls outside, see so-arm100-sim; all other
ranges, latency included, as in `--dr full`; so-arm100-sim 552e603 or later), 3 M steps, seeds
0–5, then evaluates both on `nominal`, `real_fit` and `laggy` (100 × 5). `dr_ab.py` pairs the
arms by training seed (`runs/gap_ab_*.json` → `runs/dr_ab.json`), mean ± sd over the 6 training seeds:

| physics | A: --dr full | B: --dr centred | B - A (paired) |
|---|---|---|---|
| nominal | 0.962 +- 0.042 | 0.959 +- 0.044 | -0.003 +- 0.075 |
| real_fit | 0.962 +- 0.037 | 0.973 +- 0.036 | +0.012 +- 0.068 |
| laggy | 0.559 +- 0.121 | 0.681 +- 0.119 | +0.122 +- 0.188 |
| **gap: nominal - real_fit** | -0.000 +- 0.017 | -0.015 +- 0.023 | |

Centring the DR on the `real_fit` setting does not measurably change success on `nominal` or `real_fit`:
both paired differences are smaller than their spread, and neither arm has a nominal − `real_fit`
gap larger than its spread. Arm B, which never sees nominal servo physics, does not lose on it.
The largest effect is on `laggy` (3-step latency, outside both arms' DR): B is ahead in 4 of 6
seeds (+0.056, +0.224, +0.310, +0.318, -0.064, -0.110) and no less seed-dependent (sd 0.119 vs 0.121).
Seeds 0–3 alone gave +0.227 ± 0.122 with B ahead in every seed; seeds 4 and 5 both reversed it. At 6 seeds
the mean lead is smaller than its spread (paired t = 1.59, under the 2.57 needed for p < 0.05 at 5 df), so
it is not a shown effect. The analyses below cover seeds 0–3 only (seeds 4–5 not yet run
through them). On those seeds it is
not the slower servo at evaluation time: with the same 3-step lag on B's centre servo (kp 0.71×,
frictionloss 2.5×; `tools/lag_servo.py` → `runs/gap_lagsoft_*.json`) arm A does not recover
(0.451 ± 0.070) and B stays ahead in every seed (+0.225 ± 0.110). The lag tolerance is in how
B's policy was trained. It is not a gentler controller either: on `nominal` and `laggy` alike all
eight policies drive near bang-bang, mean |action| 0.900–0.939 with 81–88 % of action components at
the ±1 clip, and the two arms' ranges overlap (`tools/action_stats.py` → `runs/action_stats.json`,
50 episodes each). Under lag both kinds of failure occur (`tools/lag_failmode.py` →
`runs/lag_failmode.json`, per-step `grasped` flag, 100 episodes per policy): episodes that grasp
the cube at some step and still fail are 22–26 % for A and 7–20 % for B, lower for B in every
seed; episodes with no grasp at all are 9–41 % for A and 4–13 % for B, and carry most of A's
seed-to-seed spread. B does not hold the cube better: it makes more grasp contacts (149–180
onsets per 100 episodes against 93–144 for A, more in every seed) and loses more of them in three
of four seeds (59–111 against 58–77; seed 3: 59 against 61), 56–78 % of losses with the cube still on the table. That fits a policy
that tries again after losing contact; the flag also counts brief contacts, so this is a reading
of the counts, not a measured mechanism. Four seeds; read it as a direction, not an effect size.

The lead is specific to lag. The same eight policies on the other held-out cells
(`runs/gap_abx_*.json`, 100 × 5 each), paired B − A: heavy +0.035 ± 0.070, weak +0.032 ± 0.065,
noisy +0.048 ± 0.092, small +0.072 ± 0.100, each smaller than its spread and none with B ahead in
all four seeds. `slippery` is left out: it is inert (see below) and repeats `nominal`.

Arm C, `--dr both` (`DRConfig.real_both()`: kp 0.38–0.77×, frictionloss 1.7–2.8×, spanning the
per-episode fits of both real SO-100 datasets; so-arm100-sim aa9dcc6 or later), same recipe, 3 M
steps, training seeds 0–2 only, against arm A on the same seeds (`python dr_ab.py --b both --prefix
gap_ab gap_abx` → `runs/dr_ab_both.json`; `weak`, kp 0.45×, is inside C's range, not held out):

| physics | A: --dr full | B: --dr both | B - A (paired) |
|---|---|---|---|
| nominal | 0.956 +- 0.054 | 0.862 +- 0.099 | -0.094 +- 0.050 |
| real_fit | 0.951 +- 0.047 | 0.905 +- 0.069 | -0.046 +- 0.029 |
| laggy | 0.523 +- 0.147 | 0.702 +- 0.067 | +0.179 +- 0.157 |
| weak | 0.941 +- 0.047 | 0.926 +- 0.016 | -0.015 +- 0.038 |
| **gap: nominal - real_fit** | 0.005 +- 0.024 | -0.043 +- 0.035 | |

Widening the servo range to cover both datasets costs success on `nominal` and `real_fit`: C is
behind A in every one of the 3 seeds on both cells, by more than the spread. C leads on `laggy`
in two seeds of three (seed 0: -0.002), and `weak` is a tie despite being in C's training range. Three seeds; the arm B result above does not carry over to the wider range.

Arm D, `--dr centred_lag` (`DRConfig.real_centred_lag()`: arm B's centred servo ranges plus
`latency=(0, 4)`, which covers the 3-step `laggy` cell; so-arm100-sim 87d6413 or later), same
recipe, training seeds 0–2 (`python dr_ab.py --b centred_lag` → `runs/dr_ab_centred_lag.json`;
`weak` is not in every run and is left out). Against arm A:

| physics | A: --dr full | B: --dr centred_lag | B - A (paired) |
|---|---|---|---|
| nominal | 0.956 +- 0.054 | 0.866 +- 0.042 | -0.090 +- 0.062 |
| real_fit | 0.951 +- 0.047 | 0.926 +- 0.018 | -0.025 +- 0.061 |
| laggy | 0.523 +- 0.147 | 0.653 +- 0.015 | +0.129 +- 0.139 |
| **gap: nominal - real_fit** | 0.005 +- 0.024 | -0.060 +- 0.028 | |

Against arm B on the same seeds (`python dr_ab.py --a centred --b centred_lag` →
`runs/dr_ab_centred_lag_vs_centred.json`):

| physics | A: --dr centred | B: --dr centred_lag | B - A (paired) |
|---|---|---|---|
| nominal | 0.959 +- 0.053 | 0.866 +- 0.042 | -0.093 +- 0.039 |
| real_fit | 0.984 +- 0.023 | 0.926 +- 0.018 | -0.058 +- 0.010 |
| laggy | 0.720 +- 0.020 | 0.653 +- 0.015 | -0.067 +- 0.011 |
| **gap: nominal - real_fit** | -0.025 +- 0.031 | -0.060 +- 0.028 | |

Training on the lag does not buy lag tolerance. D is behind B on every cell in every one of the 3
seeds, `laggy` included (paired t = -10.59, past the 4.30 critical value for 2 df). Against A, D's
`laggy` lead (paired t = 1.61) is inside the spread. The rule fixed in `docs/NEXT.md` (D − A above
2.57 at 6 seeds and above B − A) cannot be met: D is below B on `laggy` by 0.060–0.080 per seed, so
seeds 3–5 were not trained. Arm B's `laggy` edge comes from something other than delay coverage.

### Results

| method | metric | value | condition |
|---|---|---|---|
| PPO, lift from scratch, nominal | steps to lift ≥ 0.6 (rolling 100) | 0.996 M | seed 0; final eval 1.00 over 20 episodes |
| PPO, curriculum reach → push → lift | steps to lift ≥ 0.6 | not reached in 20 M | stuck on push; 0.45 on push, lift never started |
| PPO, lift from scratch, `--dr full` | rolling success | ≤ 0.09 through 4.9 M | stalled, stopped |
| nominal-trained policy, 30 M steps (control) | mean drop vs own nominal | 0.108 (-0.010 to 0.226) | 4 training seeds, 95 % interval, Kaggle CPU |
| DR fine-tuned policy, 30 M steps | mean drop vs own nominal | 0.050 (-0.009 to 0.109) | 4 training seeds, 95 % interval, Kaggle CPU |
| nominal-trained policy | mean drop vs own nominal | 0.152 | 5 active held-out cells, training seed 0 only |
| DR fine-tuned policy (+10 M steps) | mean drop vs own nominal | 0.067 | 5 active held-out cells, training seed 0 only |
| training throughput, 8 workers | env-steps/s | 3,043 (chunk 1), 2,425 (chunk 2) | chunk 2 on a shared host; DR fine-tune 2,546 |
| one 20 M-step run | wall-clock | 2 h 10 min | 59 + 71 min (chunk 2 read 70 until 2026-12-24; its run summary gives 71.2) |
| ONNX export (DR fine-tune) | 1-thread latency p50 / p99 | 0.008 / 0.015 ms | n = 2000; max \|torch − onnx\| 2.1e-6; 298 kB / 73,990 parameters |
| Docker image | tests inside | 54 passed, 1 skipped | 1.84 GB, built 2026-11-23 |

### Key points

- **No effect of the DR fine-tune on the held-out drop is shown once the training length is equal.** 4 training seeds: 0.108 for the control, 0.050 with DR ([result](#the-dr-fine-tune-over-4-training-seeds)).
- **The first run (seed 0) had suggested a halving, with 10 M more steps on the DR side.** 0.152 → 0.067 over five active held-out cells (until 2026-12-23 this said 0.120 → 0.056 over six: the inert `slippery` cell was averaged in), almost all of it on one cell: three steps of action latency, one step past the DR range, cost the nominal policy 0.998 → 0.458 and the DR policy 0.998 → 0.760, while the mass shift cost either at most 0.016 and the small cube and in-range `dr` cell gained 0.10–0.12.
- **The curriculum never reached lift.** Reach promoted at 54 k steps, push plateaued at rolling 0.60 against its 0.8 gate so 99.7% of the 20 M went to push, whereas lift from scratch crossed 0.6 at 0.996 M steps: the gate failed, not the transfer.
- **DR from scratch stalled.** The recipe that crossed 0.6 on nominal physics at 1.0 M peaked at 0.09 at 2.7 M under `--dr full`, sat at exactly 0 for the last 1,345 updates and a return of 15–30 (nominal was at 191 at 1 M), and was replaced by a 10 M-step fine-tune of the nominal policy.
- **Two training failures were visible only in the diagnostics.** Without `--target-kl 0.02` the clip fraction hit 0.77, approximate KL 1.44 and σ collapsed 0.50 → 0.054; with it, lift learned to hover the cube at 4.8–4.9 cm under the 5.0 cm line (0 of 20 probe episodes crossed) because success terminated the episode, fixed by `--no-terminate-on-success` for training only.
- **The seed 0 table has one training seed per column, and 30 M vs 20 M steps.** Its ± is over evaluation seeds of one trained policy. The 4-seed comparison adds the 30 M-step nominal control; nothing here is a claim about the physical arm.

<details><summary><b>The two questions, what is in the box, and the algorithm</b></summary>

The question this repository answers is not "can PPO learn to lift a cube in
simulation" -- it can -- but two measured ones:

1. **Does training under randomised physics buy success on physics outside
   the randomisation range?** The bench defines seven held-out cells
   (`heavy`, `slippery`, `weak`, `laggy`, `noisy`, `small`, and `nominal`
   as the reference), each outside the DR range in at least one factor. A
   nominal-trained and a DR-trained policy are evaluated on all of them
   under the same 100-episode × 5-seed protocol, and the table above is the
   result.
2. **Does the curriculum buy anything?** Steps-to-threshold on `lift` with
   the reach → push → lift curriculum versus `lift` from scratch, same
   budget, same seeds.

**Status: measured on 2026-09-24, one training seed.** Nominal from
scratch reaches lift ≥ 0.6 at 1.0 M steps; DR from scratch stalled (rolling
success ≤ 0.09 through 4.9 M) and was stopped; a DR fine-tune of that nominal policy had half the mean
held-out drop (0.152 → 0.067), almost all of it on action latency; the
[4-seed comparison](#the-dr-fine-tune-over-4-training-seeds) replaces this as the result. The
curriculum never reached lift: it cleared reach at 54 k steps, then
plateaued on push (rolling success at most 0.60 against the 0.8 gate) for
the rest of the 20 M. Every number
comes from the named command and its JSON, never from a keyboard.

### What is in the box

```
so_arm100_rl/
  ppo.py           PPO: Gaussian actor, separate critic, GAE with termination AND truncation,
                   running normaliser, checkpoints, throughput monitor
  curriculum.py    stage promotion on rolling success; steps-to-threshold bookkeeping
  normalizer.py    Welford running mean/var, frozen for evaluation and export
  boxcheck.py      refuse to start on a busy machine
train.py           the training entry point; chunked, resumable
eval_gap.py        bench protocol on every held-out physics cell -> runs/gap_<tag>.json
compare_gap.py     nominal-trained vs DR-trained, the headline table
export_onnx.py     normaliser + actor mean as one ONNX graph, verified, timed on one thread
tests/             21 checks incl. a hand-computed GAE case and a bit-exact resume
```

### The algorithm, and the two places it differs from a textbook PPO

The loop is adapted from the author's `ppo-from-scratch` (clipped surrogate,
GAE, orthogonal init, separate trunks). Two things the cart-pole never
forced:

- **Two kinds of episode end.** These tasks *terminate* on success (there is
  no future to bootstrap) and *truncate* on the step limit (there is, and it
  is the value of the state the episode ended in, which the bench's vector
  env carries as `terminal_obs`). Treating a truncation as a termination
  zeroes the bootstrap and corrupts the value target for roughly
  1/(1−γ) ≈ 100 steps before every step limit. `tests/test_gae.py` has a
  four-step case with one of each, worked by hand. Terminating on success
  turned out to be exploitable on `lift`, so training there runs with
  `--no-terminate-on-success`; see the three training failures below.
- **A running observation normaliser.** The 25-d state mixes radians,
  metres and a scaled velocity; group RMS spans more than an order of
  magnitude. The normaliser is updated from rollouts and **frozen** at
  evaluation and export, so the policy measured is the policy trained.

Actions are clipped to [−1, 1] at the env boundary while the log-probability
uses the unclipped sample. That is biased and common; the saturation
fraction is logged and reported so its size is visible.

</details>

<details><summary><b>Curriculum</b></summary>

Stages `reach → push → lift` (`pick_place` with `--task pick_place`).
Promotion when the rolling success over the last 100 finished episodes
reaches 0.8 (reach, push) or 0.6 (lift). Weights and normaliser are kept
across the promotion, the learning-rate anneal restarts, the vector env's
task is swapped. `--no-curriculum` trains the final task from scratch with
the same budget.

What transfers between stages is the joint-space skill of putting the end
effector at a point; what does not is anything about contact. Whether that
is worth the steps spent on reach and push is the measurement:

| run | steps to lift ≥ 0.6 (rolling 100) | final eval success (20 episodes) | seeds run |
|---|---|---|---|
| curriculum | not reached in 20 M (stuck on push) | 0.45 on push; lift never started | 1 (seed 0) |
| from scratch | 0.996 M | 1.00 | 1 (seed 0) |

One seed, so these are one sample each and carry no spread; the plan's three
seeds did not fit the CPU budget. From scratch, `lift` crossed 0.6 inside the
first million steps once `--no-terminate-on-success` removed the hover
exploit, which leaves the curriculum little room to win on this task.

It did not win; it did not finish. Reach promoted at 54 k steps, then push
plateaued: rolling success peaked at 0.60 (at 17.2 M) against its 0.8 gate,
so 99.7% of the budget went to push and lift was never trained. What
failed is the gate, not the transfer: on this bench, push at 0.8 is a harder
bar than lift at 0.6 is from scratch, so a curriculum ordered by intuition
blocked the task it was meant to help. The 0.8 gate is also above the scripted
expert's mean on push (0.76 ± 0.07 over 5 seeds, nominal, so-arm100-sim).

A lower gate does not rescue it on steps, and that needs no training run:
`tools/push_gate_bound.py` reads the stuck run's log (`runs/push_gate_bound.json`).
Push's rolling success first reached 0.5 at 3,926,016 steps and 0.15 at
1,391,616, while lift from scratch reached 0.6 at 995,992 in total. The
curriculum cannot finish lift before it leaves push, so any push gate above
0.05 (in steps of 0.05) loses on steps-to-lift for this seed: 0.1 was first
reached at 1,308,672 steps. A gate of 0.05 promotes after 665,600 steps, which
is close to skipping push. (Corrected 2026-12-27: this said a gate of 0.1
promotes after 68,608 steps. The 12 successes in that window were reach
episodes: the rollout that promoted reach finished on reach, and `train.py`
counted those as push. It no longer does; no other number here used that
window.) One seed, and a claim about steps on `lift`
only: it does not rule out a curriculum helping final success or a task that
from-scratch PPO cannot learn.

```
F="--dr none --seed 0 --target-kl 0.02 --no-terminate-on-success"
nice -n 10 python train.py --task lift --curriculum    $F --out runs/lift_cur_nominal
nice -n 10 python train.py --task lift --no-curriculum $F --out runs/lift_scr_nominal
```
`runs/<tag>/summary.json → reached_threshold_at`.

</details>

<details><summary><b>Three training failures, kept as evidence</b></summary>

All three runs were stopped, not tuned into silence, and their logs and
checkpoints are kept (`runs/*_aborted/`, `runs/lift_scr_dr_stalled/`,
gitignored with the other runs).

**1. Step size, without a KL stop.** The first curriculum run used plain
clipped PPO, 8 epochs per update. By 4.46 M steps it was still on `push`
with rolling success 0.02, clip fraction 0.77, approximate KL 1.44 and the
policy σ collapsed from 0.50 to 0.054: each update moved the policy far past
the clip region, and the collapsed σ stopped exploration. This is the same
failure as chunk 1 of the author's biped run. Fix: `--target-kl 0.02`, which
ends the epoch loop once the last epoch's mean approximate KL exceeds the
target (`tests/test_target_kl.py`). The check is per epoch, so one update can
overshoot to about 0.04 before it stops; that is logged (`kl`, `ep`) and
visible.

**2. Reward gaming: hovering under the success line.** With the KL stop,
`lift` from scratch learned to grasp, but its rolling success stayed flat while
its return kept rising: from 0.75 M to 5.75 M steps the mean success per 0.25 M steps stayed
between 0.08 and 0.19, and the mean return went from 126 to 231. A probe
(`tools/probe_hover.py`, 20 episodes, no termination → `runs/hover_probe.json`) showed
why: with the mean action the cube was grasped for a median of 138 of 150 steps and rose to 4.8–4.9 cm, just
below the 5.0 cm success height, in 0 of 20 episodes above it; with noise on the action, in 4 of 20.
(Corrected 2026-12-28 from the run's log and the kept policy: this said that success fell from 0.24 to 0.10,
and that 3 of 20 episodes crossed the line with the mean action.) The
per-step shaping reward while grasped is up to +2.25, and success
*terminated* the episode, so crossing the line traded a future worth roughly
2.25 / (1 − γ) for a +1 bonus. The policy found the better deal. Fix:
`--no-terminate-on-success` for training only (above the line now pays
3.25/step against 2.21 below; `tests/test_terminate_flag.py`). Every
evaluation, in training and in `eval_gap.py`, still ends the episode at the
first success and counts it, so the metric the tables report did not
change -- only the incentive did. The run was stopped at 5.7 M steps.

**3. Domain randomisation from scratch stalled.** The same
recipe that crossed 0.6 on nominal physics at 1.0 M steps was run with
`--dr full`. Rolling success peaked at 0.09 at 2.7 M steps, and by 4.89 M
it had been exactly 0 for the last 1,345 updates, its return sat at 15–30 over the last 1,000 updates (the nominal run was at
191 at 1 M), σ had fallen from 0.50 to 0.36, and KL and clip fraction were
normal: not an unstable update but a policy that stopped improving while
mass, friction, gain and size moved every episode. No probe was run on it,
so where in the motion it fails is not measured.
One seed, so this says the recipe fails on seed 0, not that DR from scratch
cannot work with more steps or a curriculum. It was stopped
(`runs/lift_scr_dr_stalled/`) and replaced by the standard fix: start from
the nominal policy and fine-tune under DR (`--init-from`, fresh optimizer,
step count and LR schedule, 10 M steps; `tests/test_init_from.py`).

In all three runs the headline training metrics (rolling success, return) either
looked fine or lied. Clip fraction, KL, σ and a direct probe of the
behaviour showed the failures.

</details>

<details><summary><b>Domain randomisation and the held-out gap</b></summary>

`--dr full` samples the bench's `DRConfig` at every reset: cube mass
0.5–2×, sliding friction 0.5–1.5×, servo gain 0.6–1.4×, joint damping and
frictionloss 0.5–2×, cube half-extent 10–15 mm, 0–2 steps of action latency,
observation noise. `--dr none` trains on the vendored model as is.
The joint-damping factor has no effect: the model's passive joint damping is 0, and velocity damping comes from the actuator term.
Observation noise, in training and in the `noisy` cell, goes on the joint angles and on the cube and target positions. Joint
speeds, hand position and jaw gap stay exact, so the hand position does not carry the error of the noisy joint angles. On a
real arm it would: `noisy` is easier than real sensor noise of the same size.

The DR policy is therefore the nominal policy fine-tuned for 10 M more
steps under `--dr full` (see failure 3), so the comparison is "same policy,
with and without a DR fine-tune", and the DR column has seen 30 M steps to
the nominal column's 20 M.

Both policies are then evaluated on the bench's `EVAL_PHYSICS`, every cell of
which sits **outside** that range in at least one factor, plus a `dr` cell
(in-range sampling, the DR policy's home turf). The headline table:

```
python eval_gap.py --ckpt runs/lift_scr_nominal/policy.pt --task lift --tag nominal --jobs 8
python train.py --task lift --no-curriculum --dr full --seed 0 --target-kl 0.02 \
    --no-terminate-on-success --total-steps 10000000 \
    --init-from runs/lift_scr_nominal/policy.pt --out runs/lift_ft_dr
python eval_gap.py --ckpt runs/lift_ft_dr/policy.pt       --task lift --tag dr      --jobs 8
python compare_gap.py runs/gap_nominal.json runs/gap_dr.json
```

| physics | nominal-trained | DR fine-tuned | delta |
|---|---|---|---|
| nominal | 0.998 ± 0.004 | 0.998 ± 0.004 | +0.000 |
| heavy (mass 3×) | 0.986 ± 0.005 | 0.982 ± 0.011 | −0.004 |
| slippery (friction 0.3×, inert) | 0.998 ± 0.004 | 0.998 ± 0.004 | +0.000 |
| weak (kp 0.45×) | 0.982 ± 0.013 | 1.000 ± 0.000 | +0.018 |
| laggy (3 steps) | 0.458 ± 0.052 | 0.760 ± 0.030 | **+0.302** |
| noisy (3× obs noise) | 0.956 ± 0.017 | 0.948 ± 0.024 | −0.008 |
| small (18 mm wide) | 0.848 ± 0.030 | 0.966 ± 0.027 | +0.118 |
| dr (in-range) | 0.874 ± 0.019 | 0.972 ± 0.013 | +0.098 |
| **mean drop vs own nominal** (5 active held-out cells) | 0.152 | 0.067 | −0.085 |

Each cell is 100 episodes × 5 seeds; ± is the sample standard deviation over
seeds. The mean drop is over the five active held-out cells (the in-range `dr` cell
and the inert `slippery` cell are excluded), with a gain counted as a negative drop. Output of `compare_gap.py`. The scripted expert's own numbers on the same cells are in the bench
repository and are the ceiling to read these against.

In this one run the fine-tuned policy has half the mean drop, and almost all of it is one cell:
three steps of action latency, one step past the DR range, costs the
nominal policy more than half its success (0.998 → 0.458) and the DR policy
a quarter (0.998 → 0.760). The mass shift costs either policy at most 0.016.
The friction row says nothing at all: the `slippery` cell is inert (see the
bench README), so it equals nominal by construction. The small cube and
the in-range DR cell gain 0.10–0.12. Two things weaken the claim: one
training seed per column (the ± is over evaluation seeds only, so it says
nothing about how a second training run would land), and the DR column
has 10 M more steps of training, so part of the gain may be training
length rather than randomisation. The 4-seed comparison has the 30 M-step nominal
control that separates the two: [result](#the-dr-fine-tune-over-4-training-seeds).

What the table does and does not show: a smaller mean drop for the DR policy
is evidence that randomisation over *these* factors transfers to shifts in
*these* factors. It says nothing about a real SO-ARM100, whose unmodelled
effects (backlash, cable friction, camera latency) are not in either column.

</details>

<details><summary><b>Budget and ONNX export</b></summary>

### Budget

One env step is 25 physics steps plus observation and reward. The bench's
throughput sweep gives env-steps/s at 8 processes; PPO adds the forward
passes and the update on top.

```
budget_hours = total_steps / (env_steps_per_s_training × 3600)
```

| quantity | value |
|---|---|
| training env-steps/s, 8 workers (`train.py` log, mean over updates) | 3,043 (chunk 1), 2,425 (chunk 2) |
| steps to lift ≥ 0.6 with curriculum | not reached in 20 M (stage stuck at push) |
| wall-clock for one 20 M-step run | 2 h 10 min (59 + 71 min) |

Runs are chunked (`--chunk-steps`, `--resume`) because the machine is shared
and is never left unattended; the checkpoint carries model, optimizer,
normaliser, RNG and curriculum state, and `tests/test_checkpoint.py` asserts
two updates after a reload equal two without one, bit for bit. The
throughput monitor warns when the rolling env-steps/s drops more than 20 %
below the first five updates; the box cannot read its own temperature, and
CPU contention looks identical, so the warning says to check both.

The chunk-2 rate is lower because the Windows host was running other desktop
programs at the same time (host CPU 24–29 % busy, clock at 190–196 % of base,
so boosting, not throttled; nothing else ran inside WSL). The warning fired
and is recorded in `summary.json` as `throughput_warning: true`. Treat 3,043
as the clean figure and 2,425 as what a shared machine gives. Action
saturation, the fraction of sampled actions clipped at ±1, ended at 58 % for
the nominal run and 78 % for the DR fine-tune: the log-probability bias noted
above is not small on this task. The DR fine-tune ran at 2,546 env-steps/s
mean, 10 M steps in 68 min, on the same shared host.

### ONNX export

```
python export_onnx.py --ckpt runs/lift_ft_dr/policy.pt --out runs/policy.onnx
```

The normaliser is folded into the graph so the artifact takes raw
observations; the export is verified against PyTorch to 1e-5 on 1000 random
observations before any latency is quoted. The exported policy is the DR
fine-tune. At 8 µs a step the network is not the bottleneck anywhere in
this stack: in training, 8 workers at ~3,040 env-steps/s spend ~2.6 ms of
one core per env step, roughly 300 times the forward pass. Output
`runs/onnx.json`.

| | value |
|---|---|
| 1-thread latency p50 / p99, ms (n = 2000) | 0.008 / 0.015 |
| max \|torch − onnx\| (1000 observations) | 2.1e-6 |
| size / parameters | 298 kB / 73,990 |

</details>

## The DR fine-tune over 4 training seeds

Added 2026-12-29. Three policies per training seed (1 to 4): 20 M steps on nominal physics, then 10 M steps more either on nominal
physics (the control) or under `--dr full`. Same start file, flags and seed for both; only `--dr` differs. All on the corrected bench
(so-arm100-sim 23fd08a). Each policy: 100 episodes × 5 evaluation seeds per cell. Trained and evaluated in private Kaggle CPU sessions.
Plan and rule, written before the first run: [kaggle/PLAN.md](../kaggle/PLAN.md). In brackets: 95 % t interval over the 4 training seeds.

| policy | mean drop vs own nominal | mean held-out success | drop per training seed 1/2/3/4 |
|---|---|---|---|
| nominal, 20 M steps | 0.138 (-0.043 to 0.318) | 0.609 (-0.044 to 1.263) | 0.276 / -0.001 / 0.145 / 0.130 |
| nominal, 30 M steps (control) | 0.108 (-0.010 to 0.226) | 0.631 (-0.038 to 1.300) | 0.128 / -0.001 / 0.141 / 0.164 |
| nominal 20 M, then `--dr full` 10 M | 0.050 (-0.009 to 0.109) | 0.693 (-0.043 to 1.428) | 0.047 / 0.000 / 0.086 / 0.067 |

- Compared with the control, DR changes the mean drop by -0.058 (-0.127 to +0.010) and the mean held-out success by +0.061 (-0.005 to +0.128).
- **By the rule: no effect of DR shown.** With 4 seeds only a large effect can be seen, so this does not mean that DR has no effect. Training seed 2 never learned the lift (success 0.000 on nominal physics in all three policies) and stays in every average. A policy that never lifts has no success to lose, so its drop is about 0 with and without DR.
- Seen after the result, so not a finding: in the 3 training seeds that learned the lift, the drop is smaller with DR every time (by 0.081, 0.055, 0.098). The seed that did not learn adds a difference of -0.001, which lowers the mean and widens the interval. A real test of this needs new seeds and a rule for failed runs, written first.
- The 10 M extra steps alone, without DR, change the mean drop by -0.029 (-0.158 to +0.100).
- Without the `laggy` cell, DR changes the mean drop by -0.027 (-0.073 to +0.019).
- The old headline, 0.152 → 0.067, was training seed 0. It is not in this average, because it suggested the claim, and it compared 30 M with 20 M steps.
- Limits: 4 training seeds, one task in simulation, one DR range. The rule covers the two differences of the first line only; the per-cell differences below have no decision attached.

| cell, mean success | nominal 20 M | nominal 30 M | DR fine-tune | DR minus nominal 30 M |
|---|---|---|---|---|
| `nominal` | 0.747 | 0.740 | 0.742 | +0.003 (-0.019 to +0.025) |
| `heavy` | 0.745 | 0.728 | 0.721 | -0.007 (-0.040 to +0.025) |
| `slippery` | 0.747 | 0.740 | 0.742 | +0.003 (-0.019 to +0.025) |
| `weak` | 0.738 | 0.708 | 0.738 | +0.030 (-0.058 to +0.119) |
| `laggy` | 0.344 | 0.360 | 0.546 | +0.186 (-0.039 to +0.411) |
| `noisy` | 0.737 | 0.723 | 0.715 | -0.008 (-0.057 to +0.040) |
| `small` | 0.484 | 0.637 | 0.742 | +0.106 (-0.082 to +0.294) |
| `real_fit` | 0.749 | 0.741 | 0.744 | +0.003 (-0.010 to +0.016) |
| `dr` | 0.666 | 0.632 | 0.710 | +0.078 (-0.025 to +0.180) |

<details>
<summary>Every training seed</summary>

| policy | training seed | nominal | heavy | slippery | weak | laggy | noisy | small | real_fit | dr |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal 20 M | 1 | 1.000 | 1.000 | 1.000 | 0.988 | 0.434 | 0.988 | 0.208 | 1.000 | 0.866 |
| nominal 20 M | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.004 | 0.000 | 0.000 | 0.000 | 0.000 |
| nominal 20 M | 3 | 1.000 | 0.998 | 1.000 | 0.998 | 0.478 | 0.982 | 0.820 | 1.000 | 0.914 |
| nominal 20 M | 4 | 0.988 | 0.982 | 0.988 | 0.966 | 0.458 | 0.976 | 0.908 | 0.996 | 0.884 |
| nominal 30 M | 1 | 0.992 | 0.988 | 0.992 | 0.976 | 0.522 | 0.986 | 0.846 | 0.996 | 0.834 |
| nominal 30 M | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.004 | 0.000 | 0.000 | 0.000 | 0.000 |
| nominal 30 M | 3 | 0.970 | 0.944 | 0.970 | 0.872 | 0.418 | 0.936 | 0.974 | 0.976 | 0.852 |
| nominal 30 M | 4 | 0.996 | 0.980 | 0.996 | 0.984 | 0.498 | 0.970 | 0.726 | 0.992 | 0.844 |
| DR fine-tune | 1 | 0.992 | 0.954 | 0.992 | 0.982 | 0.860 | 0.942 | 0.986 | 0.990 | 0.982 |
| DR fine-tune | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DR fine-tune | 3 | 0.992 | 0.958 | 0.992 | 0.986 | 0.622 | 0.964 | 1.000 | 0.990 | 0.906 |
| DR fine-tune | 4 | 0.986 | 0.970 | 0.986 | 0.986 | 0.704 | 0.952 | 0.984 | 0.996 | 0.952 |

</details>

Files: `runs/gap_seeds_*.json` (one per policy) and `runs/dr_seeds.json`, written by `kaggle/merge_seeds.py`.

## Reproducing

```
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt          # includes the bench from its tag
pip install -e .
./verify.sh                              # tests + the measurement commands
```

`docker build -t so-arm100-rl . && docker run --rm so-arm100-rl` runs the
tests in a clean image (no GL; nothing here renders). Image built on 2026-11-23 and its default command passed inside it (54 tests passed, 1 skipped), image size 1.84 GB.

<details><summary><b>Limits, stated</b></summary>

- State-based: the policy sees the cube's true position. Image-based control
  is the imitation and language repositories' problem, not this one's.
- The DR ranges and the held-out cells are the bench's; a different choice
  gives a different table.
- One arm, one cube, four tasks. Nothing about clutter, occlusion or
  multi-object reasoning.
- One training seed per configuration, except the DR A/B arms (3 or 6) and the 4-seed
  comparison. Every other ± is over evaluation seeds of one trained policy.
- No claim about hardware. See the gap section.

</details>
