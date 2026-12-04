"""Restore the original team EDA inputs from the locally supplied ZIP. No downloads or Git writes."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / "reference" / "source_files.csv"
SHARED = {
    "input/modeling_dataset_15.csv": ROOT / "data/processed/modeling_dataset_15.csv",
    "input/splits.csv": ROOT / "data/original/data/splits.csv",
    "input/track_metadata.csv": ROOT / "data/original/data/track_metadata.csv",
}

def write_verified(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Source hash mismatch: {path.name}")
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Refusing to overwrite different file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path, help="Original team EDA_Analysis.zip (local)")
    parser.add_argument("--shared", action="store_true", help="Also prepare 3 common regression inputs in ignored data paths")
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with zipfile.ZipFile(args.zip_path) as z:
        verified = []
        for row in rows:
            rel = row["relative_path"]
            pp = PurePosixPath(rel)
            if pp.is_absolute() or ".." in pp.parts or pp.parts[0] not in ("input", "reference"):
                raise ValueError(f"Unexpected path: {rel}")
            data = z.read("EDA_Analysis/" + rel)
            dest = HERE / rel
            expected = row["sha256"]
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Source hash mismatch: {rel}")
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Refusing to overwrite different file: {dest}")
            verified.append((rel, dest, data, expected))
        if args.shared:
            for rel, _, data, expected in verified:
                if rel in SHARED and SHARED[rel].exists() and hashlib.sha256(SHARED[rel].read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Refusing to overwrite different shared file: {SHARED[rel]}")
        for rel, dest, data, expected in verified:
            write_verified(dest, data, expected)
            if args.shared and rel in SHARED:
                write_verified(SHARED[rel], data, expected)
    print(f"Verified {len(verified)} original files. EDA inputs ready; shared inputs: {args.shared}.")

if __name__ == "__main__":
    main()
