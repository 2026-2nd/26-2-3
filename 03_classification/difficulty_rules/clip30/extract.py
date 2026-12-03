"""Extract 30s S features from a track_id,audio_path CSV; no model training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import multiprocessing
import os
import platform
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
from features import OUTPUT_COLUMNS, FEATURE_COLUMNS, FEATURE_PROTOCOL, EXTRACTOR_VERSION, check_config, eligible, extract_file

_spec = importlib.util.spec_from_file_location("team3_clip30_manifest_utils", Path(__file__).resolve().parent.parent / "extract_features.py")
_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_utils)


def _one(arguments):
    job, scope = arguments
    path = job["audio_path"]
    detail = {"track_id": job["track_id"], "audio_path": str(path)}
    before = None
    try:
        before = _utils._sha256(path)
        detail["source_sha256"] = before
    except OSError as exc:
        detail["source_error"] = str(exc)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        row = extract_file(path, job["track_id"], audio_scope=scope)
    error = row.pop("_error_detail", None)
    if error:
        detail["error_detail"] = error
    detail["warnings"] = [str(w.message) for w in recorded]
    try:
        after = _utils._sha256(path)
        if before is None or before != after:
            row.update(status="error", reason="source_changed_or_hash_unavailable")
    except OSError:
        row.update(status="error", reason="source_unavailable_after_extraction")
    detail.update(status=row["status"], reason=row["reason"], grid_reason=row["grid_reason"])
    return row, detail


def run(manifest: Path, output: Path, audit: Path, *, audio_scope: str = "clip", workers: int = 1) -> int:
    if not 1 <= workers <= 8:
        raise ValueError("workers_must_be_1_to_8")
    manifest, output, audit = (Path(p).expanduser().resolve() for p in (manifest, output, audit))
    jobs, source_hash = _utils._preflight(manifest, output, audit)
    check_config()
    started = datetime.now(timezone.utc).isoformat()
    arguments = [(job, audio_scope) for job in jobs]
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        iterator = pool.map(_one, arguments)
    else:
        iterator = map(_one, arguments)
    rows, details = [], []
    try:
        for number, (row, detail) in enumerate(iterator, 1):
            rows.append(row)
            details.append(detail)
            if number % 100 == 0 or number == len(jobs):
                print(json.dumps({"processed": number, "total": len(jobs)}), flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: _utils._csv_cell(row.get(k)) for k in OUTPUT_COLUMNS} for row in rows)
    raw = text.getvalue().encode("utf-8-sig")
    complete = sum(eligible(row) for row in rows)
    old_complete = sum(eligible(row) and row["legacy_grid_status_same_clip"] == "ok" for row in rows)
    counts = {
        "input": len(jobs), "output": len(rows), "eligible": complete,
        "hold_or_error": len(rows) - complete, "legacy_same_clip_eligible": old_complete,
        "status": dict(Counter(row["status"] for row in rows)),
        "grid_status": dict(Counter(row["grid_status"] for row in rows)),
        "grid_reason": dict(Counter(row["grid_reason"] or "ok" for row in rows)),
        "feature_reason": dict(Counter(row["reason"] or "ok" for row in rows)),
    }
    report = {
        "audit_version": "clip30_feature_audit_v1", "feature_protocol": FEATURE_PROTOCOL,
        "extractor_version": EXTRACTOR_VERSION, "config_sha256": check_config(),
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": source_hash, "output_sha256": hashlib.sha256(raw).hexdigest(),
        "audio_scope": audio_scope, "workers": workers, "counts": counts,
        "code_sha256": {name: _utils._sha256(Path(__file__).resolve().parent / name) for name in ("features.py", "extract.py")},
        "environment": _utils._environment(),
        "operations": {"feature_extraction": True, "model_training": False, "model_inference": False, "labeling": False},
        "interpretation": "Technical coverage, not human difficulty validation; private per-track audit.",
        "tracks": details,
    }
    payload = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    audit.parent.mkdir(parents=True, exist_ok=True)
    with audit.open("xb") as aud:
        try:
            out = output.open("xb")
        except Exception:
            aud.close()
            audit.unlink()
            raise
        with out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
            aud.write(payload)
            aud.flush()
            os.fsync(aud.fileno())
    print(json.dumps(counts, ensure_ascii=False), flush=True)
    return 0 if complete == len(rows) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--audio-scope", choices=("clip", "full"), default="clip")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        return run(args.manifest, args.output, args.audit, audio_scope=args.audio_scope, workers=args.workers)
    except (OSError, ValueError) as exc:
        print(f"Input/output rejected: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
