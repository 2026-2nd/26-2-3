"""Join extracted features with existing RF/XGBoost predictions and apply S.

No model is loaded or trained. The reference and config are frozen, and missing
or unsuitable rows never become the negative (초급X) class by default.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from difficulty_scoring import (
    CALIBRATION_VERSION, CONFIG_SHA256, DEFAULT_CONFIG, FEATURE_COLUMNS,
    FEATURE_PROTOCOL, LABEL_VERSION, OUTPUT_COLUMNS, PREDICTION_COLUMNS,
    REFERENCE_ROWS, REFERENCE_SHA256, RULE_VERSION, SCORER_VERSION,
    RuleInputError, classify_track, load_reference, load_rule_config,
    normalize_track_id, read_table, sha256_bytes,
)


def _csv_cell(value):
    if value is None:
        return ""
    return repr(value) if isinstance(value, float) else value


def _write_new_pair(output: Path, csv_bytes: bytes, audit: Path, audit_bytes: bytes) -> None:
    """Reserve both paths without overwriting any existing file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    audit.parent.mkdir(parents=True, exist_ok=True)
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
            audit_stream.write(audit_bytes)
            audit_stream.flush()
            os.fsync(audit_stream.fileno())


def run(features: Path, predictions: Path, reference: Path, output: Path, audit: Path,
        config: Path = DEFAULT_CONFIG) -> int:
    paths = [Path(p).expanduser().resolve()
             for p in (features, predictions, reference, output, audit, config)]
    features, predictions, reference, output, audit, config = paths
    inputs = {features, predictions, reference, config}
    if output == audit or output in inputs or audit in inputs:
        raise RuleInputError("output_conflicts_with_input_or_audit")
    if output.exists() or audit.exists():
        raise RuleInputError("output_or_audit_already_exists")
    for path in inputs:
        if not path.is_file():
            raise RuleInputError("input_file_not_found")
    started = datetime.now(timezone.utc).isoformat()
    load_rule_config(config)
    frozen = load_reference(reference)
    feature_rows, feature_headers, feature_hash = read_table(
        features, ("track_id", *FEATURE_COLUMNS))
    prediction_rows, prediction_headers, prediction_hash = read_table(
        predictions, ("track_id", *PREDICTION_COLUMNS))
    if not prediction_rows:
        raise RuleInputError("empty_prediction_table")
    if set(prediction_headers).intersection(OUTPUT_COLUMNS):
        raise RuleInputError("prediction_columns_conflict_with_output")
    feature_index = {normalize_track_id(row["track_id"]): row for row in feature_rows}
    prediction_ids = {normalize_track_id(row["track_id"]) for row in prediction_rows}
    rows = [classify_track(feature_index.get(normalize_track_id(row["track_id"])),
                           row, frozen) for row in prediction_rows]
    output_columns = (*prediction_headers, *OUTPUT_COLUMNS)
    counts = dict(Counter(row["decision_status"] for row in rows))
    exit_code = 2 if counts.get("hold", 0) else 0
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=output_columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows({name: _csv_cell(row.get(name)) for name in output_columns}
                    for row in rows)
    csv_bytes = buffer.getvalue().encode("utf-8-sig")
    code_root = Path(__file__).resolve().parent
    report = {
        "audit_version": "frozen_s_binary_execution_audit_v1",
        "scorer_version": SCORER_VERSION,
        "run_kind": "fixed_rule_labeling_from_existing_inputs",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "rule_version": RULE_VERSION, "calibration_version": CALIBRATION_VERSION,
        "label_version": LABEL_VERSION, "feature_protocol": FEATURE_PROTOCOL,
        "inputs": {
            "features": {"path": str(features), "sha256": feature_hash,
                         "rows": len(feature_rows), "columns": list(feature_headers)},
            "predictions": {"path": str(predictions), "sha256": prediction_hash,
                            "rows": len(prediction_rows), "columns": list(prediction_headers)},
            "reference": {"path": str(reference), "sha256": REFERENCE_SHA256,
                          "rows": REFERENCE_ROWS},
            "config": {"path": str(config), "sha256": CONFIG_SHA256},
        },
        "output": {"path": str(output), "sha256": sha256_bytes(csv_bytes),
                   "rows": len(rows), "columns": list(output_columns)},
        "join": {
            "key": "normalized_track_id", "join_type": "predictions_left_join_features",
            "prediction_order_and_values_preserved": True,
            "missing_feature_rows": len(prediction_ids - set(feature_index)),
            "unused_feature_rows": len(set(feature_index) - prediction_ids),
            "duplicate_ids_allowed": False,
        },
        "counts": {
            "decision_status": counts,
            "decision_reason": dict(Counter(row["decision_reason"] for row in rows)),
            "labels": dict(Counter(row["difficulty_grade"] for row in rows
                                   if row["difficulty_grade"] is not None)),
        },
        "operations": {
            "feature_extraction": False, "model_training": False,
            "model_inference": False, "reference_refit": False,
            "threshold_selection": False, "difficulty_labeling": True,
        },
        "code_sha256": {name: hashlib.sha256((code_root / name).read_bytes()).hexdigest()
                        for name in ("difficulty_scoring.py", "classify_difficulty.py")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "dependencies": "Python standard library only"},
        "exit_code": exit_code,
        "interpretation": "Rule-based audio proxy labels, not validated human difficulty.",
        "privacy": "Local-only inputs, labels and audit; do not publish paths or track-level data.",
    }
    audit_bytes = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                   + "\n").encode("utf-8")
    _write_new_pair(output, csv_bytes, audit, audit_bytes)
    print(json.dumps({"rows": len(rows), "decision_status": counts,
                      "exit_code": exit_code, "model_training": False,
                      "model_inference": False}, ensure_ascii=False))
    return exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    try:
        return run(args.features, args.predictions, args.reference,
                   args.output, args.audit, args.config)
    except RuleInputError as exc:
        print(f"Input rejected: {exc}. No labeling outputs were written.", file=sys.stderr)
        return 2
    except OSError:
        print("Local file read/write failed. Existing outputs were not overwritten.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
