"""Copy the team's frozen artifacts from the existing private ZIPs, without extraction of other files."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT = json.loads((HERE / "system_a_contract.json").read_text(encoding="utf-8"))


def read_member(archive: Path, member: str, expected: str) -> bytes:
    with ZipFile(archive) as z:
        if z.namelist().count(member) != 1:
            raise ValueError(f"Expected exactly one archive member: {member}")
        raw = z.read(member)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen artifact hash mismatch: {Path(member).name}")
    return raw


def prepare(model_zip: Path, rules_zip: Path, root: Path = ROOT):
    planned = []
    for m in CONTRACT["models"].values():
        raw = read_member(model_zip, "Repo_02_modeling_regression/local_only/" + m["filename"], m["sha256"])
        planned.append((root / "models" / CONTRACT["model_run"] / m["filename"], raw))
    ref = "03_classification/difficulty_rules/specification/local_only/reference_801.csv"
    raw = read_member(rules_zip, ref, CONTRACT["stage2"]["reference_sha256"])
    planned.append((root / ref, raw))
    for p, raw in planned:
        if p.exists() and p.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite existing nonidentical artifact: {p}")
    for p, raw in planned:
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            with p.open("xb") as f:
                f.write(raw)
        print(f"verified: {p.relative_to(root)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-zip", required=True, type=Path)
    p.add_argument("--rules-zip", required=True, type=Path)
    a = p.parse_args()
    prepare(a.model_zip, a.rules_zip)


if __name__ == "__main__":
    main()
