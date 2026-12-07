"""Run one explicit training stage from its recorded configuration."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "stage",
    choices=[
        "global",
        "calibrate",
        "calibrate_size",
        "calibrate_difficulty",
        "specialists",
        "sft",
        "rl",
    ],
)
parser.add_argument("--dry-run", action="store_true")
parser.add_argument("--smoke", action="store_true")
args, extra = parser.parse_known_args()
config = json.loads((ROOT / "configs/training" / (args.stage + ".json")).read_text())
command = [sys.executable, "-m", config["module"], *config["args"]]
if args.smoke:
    if args.stage == "global":
        command += [
            "--run-name",
            "smoke",
            "--output-dir",
            "outputs/smoke/global",
            "--steps",
            "1",
            "--eval-episodes",
            "1",
            "--grad-accum-steps",
            "1",
        ]
    elif args.stage == "calibrate_difficulty":
        command += [
            "--output-dir",
            "outputs/smoke/calibration_difficulty",
            "--tasks",
            "8",
        ]
    elif args.stage == "calibrate_size":
        command += ["--output-dir", "outputs/smoke/calibration_size", "--tasks", "32"]
    elif args.stage == "calibrate":
        command += ["--output-dir", "outputs/smoke/calibration", "--tasks", "12"]
    else:
        command += [
            "--run-dir",
            f"outputs/smoke/{args.stage}",
            "--steps",
            "1",
            "--eval-tasks",
            "3",
            "--grad-accum-steps",
            "1",
            "--eval-every",
            "1",
        ]
command += extra[1:] if extra[:1] == ["--"] else extra
print(shlex.join(command), flush=True)
if not args.dry_run:
    env = dict(os.environ, TABPFN_DISABLE_TELEMETRY="1")
    subprocess.run(command, cwd=ROOT, env=env, check=True)
