"""README and docs/DETAILS.md against runs/dr_seeds.json, and that file against the evaluations of every training seed."""
import sys

import dr_seeds_text as T

sys.path.insert(0, str(T.ROOT / "kaggle"))
from merge_seeds import load, merge  # noqa: E402

README, DETAILS = ((T.ROOT / f).read_text() for f in ("README.md", "docs/DETAILS.md"))
D = T.load()


def test_table_file_is_the_merge_of_the_seed_files():
    assert D["train_seeds"] == [1, 2, 3, 4]                         # all planned seeds, none left out
    again = merge(load(str(T.ROOT / "runs"), D["train_seeds"]))
    flat = lambda x: [y for v in (x.values() if isinstance(x, dict) else x) for y in flat(v)] if isinstance(x, (dict, list)) else [x]
    stored, again = flat({k: D[k] for k in again}), flat(again)     # the last digit of statistics.stdev depends on the Python version
    assert len(D) == 10 and len(stored) == len(again)
    assert all(a == b if isinstance(a, (str, bool)) else abs(a - b) < 1e-12 for a, b in zip(stored, again))


def test_tables_and_sentences_are_the_file():
    for line in T.arm_table(D) + T.cell_table(D) + T.seed_table(D) + T.readme_rows(D):
        assert line in DETAILS.splitlines(), line
    for line in T.readme_rows(D):
        assert line in README.splitlines(), line
    for s in T.sentences(D):
        assert s in DETAILS, s
    assert T.sentences(D)[0] in README


def test_the_conclusion_is_the_one_of_the_rule():
    assert f"**By the rule: {D['conclusion']}.**" in DETAILS
    a, b = (f"{D['drop'][k]['mean']:.3f}" for k in ("nom30", "dr30"))
    assert f"Over {len(D['train_seeds'])} training seeds, no effect of a domain-randomised fine-tune on the mean held-out drop is shown, compared with the same amount of extra training on nominal physics ({a} without, {b} with)" in README
    assert D["halves"] is False
    weak = [s for s, x in zip(D["train_seeds"], D["cells"]["nom20"]["nominal"]["per_seed"]) if x < 0.6]
    assert weak == [2]
