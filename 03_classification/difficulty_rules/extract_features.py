"""Extract the three legacy S inputs from an explicit local-audio manifest.

Usage:
  python extract_features.py --manifest local_only/audio_manifest.csv \
    --output local_only/difficulty_features.csv --audit local_only/extraction_audit.json

The CSV contains track IDs and extracted values, never source paths or detailed
exceptions. The audit is private: it contains source paths, file hashes and
diagnostics. There is no downloader, classifier, labeling or overwrite option.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from feature_extraction import (
    EXTRACTOR_VERSION, FEATURE_COLUMNS, FEATURE_PROTOCOL, OUTPUT_COLUMNS,
    REQUIRED_LIBROSA_VERSION, extract_file,
)


AUDIT_VERSION = "legacy_three_feature_manifest_audit_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_track_id(value: str) -> str:
    """Same CSV-string normalization as the existing difficulty-rule join."""
    text = value.strip()
    if not text or text.casefold() in {"nan", "none", "null", "inf", "+inf", "-inf"}:
        raise ValueError("invalid_track_id")
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", text):
        return str(int(text.split(".", 1)[0]))
    return text


def _read_manifest(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if (reader.fieldnames is None or len(reader.fieldnames) != 2
            or set(reader.fieldnames) != {"track_id", "audio_path"}):
        raise ValueError("manifest_requires_exactly_track_id_and_audio_path_columns")
    jobs, seen = [], set()
    for number, row in enumerate(reader, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError("malformed_manifest_row")
        key = _normalize_track_id(row["track_id"])
        if key in seen:
            raise ValueError("duplicate_normalized_track_id")
        seen.add(key)
        text = row["audio_path"].strip()
        if not text or "\0" in text:
            raise ValueError("empty_or_invalid_audio_path")
        audio = Path(text).expanduser()
        if not audio.is_absolute():
            audio = path.parent / audio
        jobs.append({
            "track_id": row["track_id"], "normalized_track_id": key,
            "audio_path": audio.resolve(), "manifest_line": number,
        })
    if not jobs:
        raise ValueError("empty_manifest")
    return jobs, hashlib.sha256(raw).hexdigest()


def _preflight(manifest: Path, output: Path, audit: Path) -> tuple[list[dict[str, Any]], str]:
    if not manifest.is_file():
        raise ValueError("manifest_not_found")
    if output == audit:
        raise ValueError("output_and_audit_must_differ")
    if output.exists() or audit.exists():
        raise ValueError("output_or_audit_already_exists")
    jobs, manifest_hash = _read_manifest(manifest)
    sources = {manifest, *(row["audio_path"] for row in jobs)}
    if output in sources or audit in sources:
        raise ValueError("output_or_audit_conflicts_with_input")
    return jobs, manifest_hash


def _eligible(row: dict[str, Any]) -> bool:
    if row["status"] != "ok" or row["grid_status"] != "ok":
        return False
    for key in FEATURE_COLUMNS:
        value = row.get(key)
        if value is None or isinstance(value, bool):
            return False
        try:
            if not math.isfinite(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _environment() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "scipy", "librosa", "numba", "llvmlite", "soundfile"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, timeout=10, check=True,
        )
        ffmpeg_version = result.stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        ffmpeg_version = None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": packages, "ffmpeg": ffmpeg_version,
        "required_librosa": REQUIRED_LIBROSA_VERSION,
        "historical_audio_environment": {
            "numpy": "2.5.5", "scipy": "1.18.1", "pandas": "2.2.3",
            "librosa": "0.11.0", "numba": "0.68.1",
            "note": "Historical record; present-run versions are reported separately above.",
        },
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else ""
    return value


def run(manifest: Path, output: Path, audit: Path) -> int:
    """Write new feature/audit files; exit 2 when any row is not label-eligible."""
    manifest = Path(manifest).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    audit = Path(audit).expanduser().resolve()
    jobs, manifest_hash = _preflight(manifest, output, audit)
    started = datetime.now(timezone.utc).isoformat()
    rows, details = [], []
    for job in jobs:
        path = job["audio_path"]
        detail = {
            "track_id": job["track_id"], "normalized_track_id": job["normalized_track_id"],
            "manifest_line": job["manifest_line"], "audio_path": str(path),
            "audio_sha256": None, "audio_sha256_after": None,
        }
        try:
            detail["audio_sha256"] = _sha256(path)
        except OSError as exc:
            detail["source_hash_error"] = f"{type(exc).__name__}: {exc}"
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            row = extract_file(path, job["track_id"])
        if detail["audio_sha256"] is not None:
            try:
                detail["audio_sha256_after"] = _sha256(path)
                if detail["audio_sha256_after"] != detail["audio_sha256"]:
                    row.update(status="error", reason="source_changed_during_extraction")
            except OSError as exc:
                row.update(status="error", reason="source_unavailable_after_extraction")
                detail["source_hash_after_error"] = f"{type(exc).__name__}: {exc}"
        elif row["status"] == "ok":
            # Successful decoding alone cannot certify the source-file audit.
            row.update(status="error", reason="source_hash_unavailable")
        private_error = row.pop("_error_detail", None)
        if private_error:
            detail["error_detail"] = private_error
        if recorded:
            detail["warnings"] = [
                {"category": item.category.__name__, "message": str(item.message)}
                for item in recorded
            ]
        detail.update({
            "status": row["status"], "grid_status": row["grid_status"],
            "grid_reason": row["grid_reason"], "reason": row["reason"],
            "pcm_sha256": row["pcm_sha256"], "eligible_for_rule": _eligible(row),
        })
        rows.append({key: row.get(key) for key in OUTPUT_COLUMNS})
        details.append(detail)
    complete = sum(_eligible(row) for row in rows)
    exit_code = 0 if complete == len(rows) else 2
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: _csv_cell(row[key]) for key in OUTPUT_COLUMNS} for row in rows)
    csv_bytes = text.getvalue().encode("utf-8-sig")
    code_root = Path(__file__).resolve().parent
    report = {
        "audit_version": AUDIT_VERSION, "extractor_version": EXTRACTOR_VERSION,
        "feature_protocol": FEATURE_PROTOCOL,
        "run_kind": "local_audio_feature_extraction_only",
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest), "manifest_sha256": manifest_hash,
        "output_path": str(output), "output_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "feature_columns": list(FEATURE_COLUMNS), "audio_scope": "full_decoded_file",
        "sample_rate": 22050, "channels": 1, "pcm_format": "little_endian_float32",
        "operations": {
            "audio_download": False, "model_training": False, "model_inference": False,
            "difficulty_labeling": False, "feature_extraction": True,
        },
        "code_sha256": {
            name: _sha256(code_root / name)
            for name in ("feature_extraction.py", "extract_features.py")
        },
        "environment": _environment(),
        "counts": {
            "manifest_rows": len(jobs), "output_rows": len(rows),
            "eligible_for_rule": complete, "held_or_failed": len(rows) - complete,
            "status": dict(Counter(row["status"] for row in rows)),
            "grid_status": dict(Counter(row["grid_status"] for row in rows)),
        },
        "exit_code": exit_code,
        "interpretation": (
            "Eligibility is a technical extraction check, not human difficulty validation. "
            "Only the same full-audio feature definition may be paired with the frozen S reference."
        ),
        "privacy": "Local-only audit: includes source paths, identifiers and diagnostics.",
        "tracks": details,
    }
    json_bytes = (json.dumps(_json_safe(report), ensure_ascii=False, indent=2, allow_nan=False)
                  + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    audit.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a file appearing after preflight.
    # Reserve the audit first; clean up only that empty file if CSV creation fails.
    with audit.open("xb") as audit_stream:
        try:
            output_stream = output.open("xb")
        except Exception:
            audit_stream.close()
            audit.unlink()
            raise
        with output_stream:
            output_stream.write(csv_bytes)
            output_stream.flush()
            os.fsync(output_stream.fileno())
            audit_stream.write(json_bytes)
            audit_stream.flush()
            os.fsync(audit_stream.fileno())
    print(json.dumps({
        "rows": len(rows), "eligible_for_rule": complete,
        "held_or_failed": len(rows) - complete, "exit_code": exit_code,
        "model_training": False, "model_inference": False, "difficulty_labeling": False,
    }, ensure_ascii=False))
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return run(args.manifest, args.output, args.audit)
    except (ValueError, UnicodeError, csv.Error) as exc:
        # Codes are deliberately independent of local paths or track IDs.
        known = {
            "manifest_not_found", "output_and_audit_must_differ",
            "output_or_audit_already_exists", "output_or_audit_conflicts_with_input",
            "invalid_track_id", "manifest_requires_exactly_track_id_and_audio_path_columns",
            "malformed_manifest_row", "duplicate_normalized_track_id",
            "empty_or_invalid_audio_path", "empty_manifest",
        }
        code = str(exc) if str(exc) in known else "invalid_manifest_or_input_contract"
        print(f"Input rejected: {code}. No extraction outputs were written.", file=sys.stderr)
        return 2
    except OSError:
        print("Local input/output error. Existing files were not overwritten.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
