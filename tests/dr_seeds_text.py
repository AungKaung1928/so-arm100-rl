"""The tables and number sentences of the DR fine-tune over several training seeds, built from runs/dr_seeds.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"nom20": "nominal, 20 M steps", "nom30": "nominal, 30 M steps (control)", "dr30": "nominal 20 M, then `--dr full` 10 M"}


def load():
    return json.loads((ROOT / "runs/dr_seeds.json").read_text())


def num(r, sign=""):
    return f"{r['mean']:{sign}.3f} ({r['ci95'][0]:{sign}.3f} to {r['ci95'][1]:{sign}.3f})"


def arm_table(d):
    seeds = d["train_seeds"]
    out = ["| policy | mean drop vs own nominal | mean held-out success | drop per training seed " + "/".join(map(str, seeds)) + " |", "|---|---|---|---|"]
    return out + [f"| {name} | {num(d['drop'][a])} | {num(d['held'][a])} | " + " / ".join(f"{x:.3f}" for x in d["drop"][a]["per_seed"]) + " |"
                  for a, name in ARMS.items()]


def cell_table(d):
    diff = d["no_decision_attached"]["dr30_minus_nom30_per_cell"]
    out = ["| cell, mean success | nominal 20 M | nominal 30 M | DR fine-tune | DR minus nominal 30 M |", "|---|---|---|---|---|"]
    return out + [f"| `{c}` | " + " | ".join(f"{d['cells'][a][c]['mean']:.3f}" for a in ARMS) + f" | {num(diff[c], '+')} |" for c in d["cells"]["dr30"]]


def seed_table(d):
    cells = list(d["cells"]["dr30"])
    out = ["| policy | training seed | " + " | ".join(cells) + " |", "|---|---|" + "---|" * len(cells)]
    return out + [f"| {name.split(',')[0] if a != 'dr30' else 'DR fine-tune'}{' 20 M' if a == 'nom20' else ' 30 M' if a == 'nom30' else ''} | {s} | "
                  + " | ".join(f"{d['cells'][a][c]['per_seed'][i]:.3f}" for c in cells) + " |"
                  for a, name in ARMS.items() for i, s in enumerate(d["train_seeds"])]


def readme_rows(d):
    where = f"{len(d['train_seeds'])} training seeds, 95 % interval, Kaggle CPU"
    return [f"| nominal-trained policy, 30 M steps (control) | mean drop vs own nominal | {num(d['drop']['nom30'])} | {where} |",
            f"| DR fine-tuned policy, 30 M steps | mean drop vs own nominal | {num(d['drop']['dr30'])} | {where} |"]


def neg(r):
    return {"mean": -r["mean"], "ci95": [-x for x in r["ci95"][::-1]]}


def sentences(d):
    """DR against the control, what more training does alone, and the first difference without the lag cell."""
    n = d["no_decision_attached"]
    return [f"Compared with the control, DR changes the mean drop by {num(neg(d['G_drop_nom30_minus_dr30']), '+')} "
            f"and the mean held-out success by {num(d['H_held_dr30_minus_nom30'], '+')}",
            f"The 10 M extra steps alone, without DR, change the mean drop by {num(neg(n['more_training_drop_nom20_minus_nom30']), '+')}",
            f"Without the `laggy` cell, DR changes the mean drop by {num(neg(n['G_without_laggy']), '+')}"]
