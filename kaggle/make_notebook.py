"""Prints a Kaggle notebook (CPU, internet on) that runs kaggle/run_seeds.py at one commit of this repository.

    python kaggle/make_notebook.py --rev <commit on GitHub> --args "--seeds 1 2 --jobs 2" > seeds_1_2.ipynb

To continue an unfinished run, add its output as an input of the notebook and run it again.
"""
import argparse
import json

URL = "https://github.com/AungKaung1928/so-arm100-rl"

CELLS = [
    """import time
T_START = time.time()
BUDGET_HOURS = 10.8     # Kaggle stops a session at 12 h
import glob, os, shutil, subprocess
OUT, REPO, PY = "/kaggle/working/dr_seeds", "/kaggle/temp/so-arm100-rl", "/kaggle/temp/venv/bin/python"
os.makedirs("/kaggle/temp", exist_ok=True)
subprocess.run("nproc; grep -m1 'model name' /proc/cpuinfo; free -g | head -2", shell=True)""",
    """%%bash
set -e
git clone -q URL_HERE /kaggle/temp/so-arm100-rl
cd /kaggle/temp/so-arm100-rl
git checkout -q REV_HERE
pip -q install uv
uv venv -q -p 3.12 /kaggle/temp/venv
uv pip -q install -p /kaggle/temp/venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip -q install -p /kaggle/temp/venv/bin/python -r requirements.txt
uv pip -q install -p /kaggle/temp/venv/bin/python --no-deps -e .""",
    """saved = glob.glob("/kaggle/input/**/dr_seeds/settings.json", recursive=True)
assert len(saved) <= 1, f"attach only the newest output: {saved}"
if saved:
    shutil.copytree(os.path.dirname(saved[0]), OUT, dirs_exist_ok=True)
    print("continuing from", saved[0])""",
    """hours = BUDGET_HOURS - (time.time() - T_START) / 3600
rc = subprocess.run([PY, "-u", "kaggle/run_seeds.py", "--out", OUT, "--budget-h", f"{hours:.2f}"] + "ARGS_HERE".split(), cwd=REPO).returncode
print({0: "all units finished", 75: "time budget spent: attach this output and run again"}.get(rc, f"failed, exit {rc}"))
print(f"{(time.time() - T_START) / 60:.1f} min")
assert rc in (0, 75), "read the message above; finished files are kept in the output\"""",
]


def build(rev, args):
    code = [c.replace("URL_HERE", URL).replace("REV_HERE", rev).replace("ARGS_HERE", args) for c in CELLS]
    cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(True)} for c in code]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", required=True)
    ap.add_argument("--args", required=True, help="arguments for run_seeds.py, without --out and --budget-h")
    a = ap.parse_args()
    print(json.dumps(build(a.rev, a.args), indent=1))
