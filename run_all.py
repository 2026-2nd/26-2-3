"""Team 3 submission entry point. Default: public, read-only verification."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "verify": "Public integrity, metrics, link and tracked-path checks (standard library).",
    "core-tests": "Existing legacy, clip30 and System A unit tests (core pinned environment).",
    "cnn-tests": "Existing CNN unit tests (separate CNN pinned environment).",
    "review": "Execute evaluator notebook into an ignored, new local file.",
    "inputs": "Check exact local regression/model/reference input hashes and raw artist splits if available.",
    "prepare-eda": "Restore verified EDA input ZIP to original ignored paths.",
    "prepare-models": "Restore verified frozen RF/XGB and clip30 reference from authorized ZIPs.",
    "replay-regression": "Compare frozen models against saved 783 Test predictions (private inputs).",
    "predict": "Run final System A on an authorized audio or manifest (private inputs).",
    "compare30": "Reaggregate existing paired 30-song predictions (private inputs).",
    "retrain-regression": "Explicit opt-in: isolated worktree, EDA input restore, regression training and plots.",
}


def call(script, *args, cwd=ROOT):
    env = dict(os.environ, PYTHONHASHSEED="42", PYTHONIOENCODING="utf-8")
    print("+", subprocess.list2cmdline([sys.executable, script, *map(str, args)]), flush=True)
    subprocess.run([sys.executable, script, *map(str, args)], cwd=cwd, env=env, check=True)


def test_suites(*paths):
    for p in paths:
        call("-m", "unittest", "discover", "-s", p, "-v")


def resolve_input(value):
    return str(Path(value).expanduser().resolve())


def private_output(value):
    path = Path(value).expanduser().resolve()
    if not path.is_relative_to((ROOT / "local_inputs").resolve()) or path.exists():
        raise ValueError("Output must be a new path inside local_inputs/")
    return str(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="List supported stages")
    sub = p.add_subparsers(dest="command")
    v = sub.add_parser("verify")
    v.add_argument("--json-output")
    sub.add_parser("core-tests")
    sub.add_parser("cnn-tests")
    sub.add_parser("inputs")
    n = sub.add_parser("review")
    n.add_argument("--output", default="local_inputs/submission_checks/evaluator.executed.ipynb")
    e = sub.add_parser("prepare-eda")
    e.add_argument("--eda-zip", required=True)
    m = sub.add_parser("prepare-models")
    m.add_argument("--model-zip", required=True)
    m.add_argument("--clip30-zip", required=True)
    f = sub.add_parser("replay-regression")
    f.add_argument("--eda-zip", required=True)
    f.add_argument("--model-zip", required=True)
    d = sub.add_parser("predict")
    source = d.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio")
    source.add_argument("--manifest")
    d.add_argument("--track-id", default="demo01")
    d.add_argument("--audio-scope", choices=("full", "clip"), required=True)
    d.add_argument("--output-dir", required=True)
    q = sub.add_parser("compare30")
    for key in ("system-a-zip", "cnn-csv", "mapping-csv", "beginner-zip", "advanced-zip", "output-dir"):
        q.add_argument("--"+key, required=True)
    t = sub.add_parser("retrain-regression")
    t.add_argument("--eda-zip", required=True)
    t.add_argument("--workdir", required=True, help="New path outside this repository")
    t.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.list:
        for name, desc in COMMANDS.items():
            print(f"{name:20} {desc}")
        return 0
    mode = a.command or "verify"
    if mode == "verify":
        args = ["--json-output", a.json_output] if getattr(a, "json_output", None) else []
        call("tools/verify_submission.py", *args)
        test_suites("tools/tests")
    elif mode == "core-tests":
        test_suites("03_classification/difficulty_rules/tests",
                    "03_classification/difficulty_rules/clip30/tests", "integration/tests")
    elif mode == "cnn-tests":
        test_suites("02_modeling/cnn/tests")
    elif mode == "review":
        call("tools/execute_review_notebook.py", "--output", private_output(a.output))
    elif mode == "inputs":
        call("tools/check_private_inputs.py")
    elif mode == "prepare-eda":
        call("01_eda/prepare_inputs.py", resolve_input(a.eda_zip), "--shared")
    elif mode == "prepare-models":
        call("integration/prepare_clip30_inputs.py", "--model-zip", resolve_input(a.model_zip),
             "--clip30-zip", resolve_input(a.clip30_zip))
    elif mode == "replay-regression":
        call("integration/verify_regression.py", "--eda-zip", resolve_input(a.eda_zip),
             "--model-zip", resolve_input(a.model_zip))
    elif mode == "predict":
        source = ["--audio", resolve_input(a.audio), "--track-id", a.track_id] if a.audio else [
            "--manifest", resolve_input(a.manifest)]
        call("integration/predict_clip30.py", *source, "--audio-scope", a.audio_scope,
             "--output-dir", private_output(a.output_dir))
    elif mode == "compare30":
        args = []
        for k in ("system_a_zip", "cnn_csv", "mapping_csv", "beginner_zip", "advanced_zip"):
            args += ["--"+k.replace("_", "-"), resolve_input(getattr(a, k))]
        call("04_validation/system_comparison/aggregate_paired30.py", *args,
             "--output-dir", private_output(a.output_dir))
    elif mode == "retrain-regression":
        dst = Path(a.workdir).expanduser().resolve()
        if dst.exists() or dst.is_relative_to(ROOT) or a.jobs < 1:
            raise ValueError("Use a new worktree outside the original repo; jobs must be positive.")
        # Detached new worktree: all generated aggregates/models stay away from the frozen original.
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(dst), "HEAD"], check=True)
        call("01_eda/prepare_inputs.py", resolve_input(a.eda_zip), "--shared", cwd=dst)
        call("tools/check_private_inputs.py", "--regression-only", cwd=dst)
        call("02_modeling/regression/train_rf_xgb_fixed050.py", "--jobs", a.jobs, cwd=dst)
        call("02_modeling/regression/plot_rf_xgb_fixed050.py", cwd=dst)
        print("New experiment saved in separate worktree:", dst)
        print("Compare metrics to frozen source; no exact parity or new independent Test is claimed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as e:
        print("Stopped after nonzero stage exit:", e.returncode, file=sys.stderr)
        raise SystemExit(e.returncode)
    except (OSError, ValueError) as e:
        print("Stopped:", e, file=sys.stderr)
        raise SystemExit(2)
