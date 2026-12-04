"""Restore only hash-pinned team models and the new private 782-row reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from prepare_local_inputs import CONTRACT as ORIGINAL, read_member

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT = json.loads((HERE / "system_a_clip30_contract.json").read_text(encoding="utf-8"))
REF_DIR = Path("03_classification/difficulty_rules/clip30")
SHARE = "team3_difficulty_clip30_teamshare_20261203/"


def prepare(model_zip: Path, clip30_zip: Path, root: Path = ROOT):
    stage2 = CONTRACT["stage2"]
    calibration = read_member(clip30_zip, SHARE + "calibration_30s.json", stage2["calibration_sha256"])
    if calibration != (root / REF_DIR / "calibration_30s.json").read_bytes():
        raise ValueError("Team calibration differs from repository's frozen bytes")
    planned = []
    for m in ORIGINAL["models"].values():
        raw = read_member(model_zip, "Repo_02_modeling_regression/local_only/" + m["filename"], m["sha256"])
        planned.append((root / "models" / ORIGINAL["model_run"] / m["filename"], raw))
    raw = read_member(clip30_zip, SHARE + "reference_30s.csv", stage2["reference_sha256"])
    planned.append((root / REF_DIR / "local_only/reference_30s.csv", raw))
    for path, raw in planned:
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite nonidentical artifact: {path}")
    for path, raw in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(raw)
        print(f"verified: {path.relative_to(root)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-zip", required=True, type=Path)
    parser.add_argument("--clip30-zip", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.model_zip, args.clip30_zip)


if __name__ == "__main__":
    main()
