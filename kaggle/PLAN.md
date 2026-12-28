# Plan: does the DR fine-tune shrink the held-out drop, averaged over training seeds?

Written 2026-12-28, before any run. Status: **done 2026-12-29**, result at the end.

## Why

The README says a domain-randomised (DR) fine-tune halves the mean held-out drop, 0.152 → 0.067. Three problems:

1. It is one training run (seed 0).
2. That policy was trained before so-arm100-sim 23fd08a, with the old contact fields when the cube's mass or size changed.
3. The fine-tuned policy had 10 M more training steps than the policy it is compared with. "More training" and "DR" are mixed.

## Design

Three policies per training seed, all on the bench pinned in `requirements.txt` (23fd08a):

| arm | training |
|---|---|
| `nom20` | lift from scratch, nominal physics, 20 M steps |
| `nom30` | `nom20` of the same seed, then 10 M steps more on nominal physics. **The control** |
| `dr30` | `nom20` of the same seed, then 10 M steps under `--dr full` |

`nom30` and `dr30` start from the same file with the same flags, seed, fresh optimizer and learning-rate schedule. Only `--dr`
differs. All other settings are those of the published run: 8 envs, `--no-curriculum --target-kl 0.02 --no-terminate-on-success`.

- **Training seeds:** 1 to 8, in this order; as many as fit, at least 4. The number is set from the timing run alone and written
  below before the first real run. No seed is added, dropped or repeated after a result is seen.
- **Seed 0 is not in the average.** It is the run that suggested the claim, and its fine-tune used the old contact fields.
- **Scenes:** evaluation episode j of evaluation seed e resets with `10007 e + j` (e 0-4, j 0-99). Training seed s starts its envs at
  `1000 s` to `1000 s + 7`. For s = 1 to 8 no start value is an evaluation value (checked by a test).
- **Evaluation:** `eval_gap.py`, 100 episodes × 5 evaluation seeds per cell, final policy of each run, all cells.
- **Unit of analysis:** the training seed. The 500 episodes of a cell give one success rate.

## Metrics

Active held-out cells: `heavy`, `weak`, `laggy`, `noisy`, `small` (`slippery` is inert and left out, as published).

- `drop` = success on `nominal` − mean success over the five cells. The published metric.
- `held` = mean success over the five cells. Needed because a policy that gets worse on `nominal` also gets a smaller drop.

Paired per training seed, 95 % Student-t interval over training seeds:

- **G** = drop(`nom30`) − drop(`dr30`); above 0 = DR shrinks the drop.
- **H** = held(`dr30`) − held(`nom30`); above 0 = DR raises held-out success.

## Decision rule

Applied by `kaggle/merge_seeds.py` when every planned seed has all three evaluations.

| interval of G | interval of H | conclusion |
|---|---|---|
| above 0 | above 0 | the DR fine-tune shrinks the held-out drop, beyond the same amount of extra training |
| above 0 | not above 0 | the drop is smaller, but better held-out success is not shown: no claim that DR helps |
| contains 0 | any | no effect of DR shown |
| below 0 | any | the DR fine-tune makes the drop larger |

The word "halves" stays only if the first row applies and mean drop(`dr30`) ≤ 0.5 × mean drop(`nom30`).

Reported whatever the result, without a decision attached: every cell per arm and seed; `laggy` on its own; G without `laggy`;
the old comparison `nom20` against `dr30`; `nom20` against `nom30` (what more training does alone).

**A seed that does not learn stays in.** A `nom20` policy under 0.6 on `nominal` is named in the result; the averages keep it.

**A run that did not finish** is continued from its checkpoint. If a planned seed cannot be finished, the result says which one and why,
and the table is marked incomplete.

## Where

Kaggle CPU sessions (private notebooks), one seed per session. A session stops itself at 10.8 h and is continued.
`kaggle/run_seeds.py` runs the seeds, `kaggle/make_notebook.py` writes the notebook for a fixed commit.
A timing run comes first. It uses short runs whose policies are thrown away.

## Timing run and number of seeds

Written 2026-12-28 after the timing run and before the first real run. Kaggle CPU session: 4 cores, Xeon 2.20 GHz.

| trainings at once | env steps/s each | sum |
|---|---|---|
| 2 | 484, 475 | 959 |
| 3 | 339, 335, 341 | 1,015 |

These are the first 100 updates. On the published run the whole training averaged 0.88 (nominal) and 0.82 (fine-tune) of the speed of
its first 100 updates. So 40 M steps per seed take an estimated 14 to 16 h, more than one session.

**Fixed: training seeds 1, 2, 3 and 4, one per session, each session continued once** from its last checkpoint. A continued run keeps
weights, optimizer, normaliser, step count and random state of the learner; its envs start again from their first scenes.

Four seeds give a wide interval: the t factor is 3.18, so the half width is 1.6 times the spread of the paired difference. An effect smaller
than that is not detected. "No effect shown" then means exactly that, not "no effect".

## Result

**2026-12-29, all 4 seeds finished.** Compared with the control, DR changes the mean drop by -0.058 (-0.127 to +0.010) and the mean held-out success by +0.061 (-0.005 to +0.128). By the rule: no effect of DR shown.
[Tables and limits](../docs/DETAILS.md#the-dr-fine-tune-over-4-training-seeds).
