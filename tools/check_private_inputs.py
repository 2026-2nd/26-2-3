"""Check authorized local input bytes and actual FMA split overlap; never print track IDs."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from verify_submission import ROOT, REG, RULE, read_csv, read_json, sha256, require


def regression_inputs(root):
    audit = read_json(root, REG+"run_audit.json")["inputs_sha256"]
    paths = {"dataset": "data/processed/modeling_dataset_15.csv",
             "splits": "data/original/data/splits.csv",
             "metadata": "data/original/data/track_metadata.csv"}
    missing = [p for p in paths.values() if not (root/p).is_file()]
    if missing:
        raise FileNotFoundError("Missing authorized regression inputs: "+", ".join(missing))
    for key, p in paths.items():
        require(sha256(root/p) == audit[key], "Input hash mismatch: "+p)
    splits = read_csv(root, paths["splits"])
    metadata = read_csv(root, paths["metadata"])
    dataset = read_csv(root, paths["dataset"])
    ids = [r["track_id"] for r in dataset]
    sid = [r["track_id"] for r in splits]
    require(len(ids)==len(set(ids))==5258 and len(sid)==len(set(sid))==5258 and set(ids)==set(sid),
            "Dataset/split ID mismatch")
    lookup = {r["track_id"]: r["artist_id"] for r in metadata}
    require(len(lookup)==len(metadata), "Duplicate metadata IDs")
    counts = Counter(r["split"] for r in splits)
    require(counts == {"train":3678,"validation":797,"test":783}, "Fixed split row counts")
    groups = {split: set() for split in counts}
    for row in splits:
        artist = lookup.get(row["track_id"])
        require(artist not in (None, ""), "Missing artist ID")
        groups[row["split"]].add(artist)
    overlaps = {a+"_"+b: len(groups[a]&groups[b]) for a,b in (
        ("train","validation"),("train","test"),("validation","test"))}
    require(all(n==0 for n in overlaps.values()), "Actual artist overlap")
    return {"verified_sha256": len(paths), "rows": dict(counts), "actual_artist_overlap": overlaps}


def model_inputs(root):
    legacy = read_json(root, "integration/system_a_contract.json")
    clip = read_json(root, "integration/system_a_clip30_contract.json")["stage2"]
    paths = {f"models/rf_xgb_fixed050_v1/{m['filename']}":m["sha256"] for m in legacy["models"].values()}
    paths[RULE+"local_only/reference_30s.csv"] = clip["reference_sha256"]
    missing = [p for p in paths if not (root/p).is_file()]
    if missing:
        raise FileNotFoundError("Missing authorized frozen inputs: "+", ".join(missing))
    for p, expected in paths.items():
        require(sha256(root/p)==expected, "Input hash mismatch: "+p)
    return {"verified_sha256": len(paths), "model_bytes_checked_not_loaded": True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regression-only", action="store_true")
    args=p.parse_args()
    out={}
    for fn in ([regression_inputs] if args.regression_only else [regression_inputs, model_inputs]):
        try:
            out[fn.__name__]={"status":"PASS", "details":fn(ROOT)}
        except (OSError, ValueError, KeyError) as e:
            out[fn.__name__]={"status":"BLOCKED" if isinstance(e,FileNotFoundError) else "FAIL", "message":str(e)}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if all(x["status"]=="PASS" for x in out.values()) else 2


if __name__=="__main__":
    sys.exit(main())
