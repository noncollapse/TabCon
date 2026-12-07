"""Explicit paper protocols; flags after -- override the recorded defaults."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "suite",
    choices=[
        "synthetic",
        "stress",
        "cc18",
        "ood2",
        "wald_ood2",
        "ctr23",
        "wald_ctr23",
        "runtime",
        "shared_executor",
        "wald_synthetic",
        "wald_stress",
        "wald_cc18",
    ],
)
parser.add_argument("--dry-run", action="store_true")
args, extra = parser.parse_known_args()
config = json.loads((ROOT / "configs/evaluation" / (args.suite + ".json")).read_text())
command = [sys.executable, "-m", config["module"], *config["args"]]
command += extra[1:] if extra[:1] == ["--"] else extra
print(shlex.join(command), flush=True)
if not args.dry_run:
    subprocess.run(command, cwd=ROOT, check=True)
