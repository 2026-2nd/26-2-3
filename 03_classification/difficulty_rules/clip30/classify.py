"""Apply the frozen clip30 S rule independently or after RF/XGBoost selection."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scoring import (
    CALIBRATION_VERSION, DEFAULT_CALIBRATION, DEFAULT_CONFIG, FEATURE_COLUMNS,
    LABEL_VERSION, OUTPUT_COLUMNS, PREDICTION_COLUMNS, PROTOCOL, RULE_VERSION,
    SCORER_VERSION, RuleInputError, classify_track, csv_bytes, load_reference,
    normalize_track_id, read_table, sha256_bytes, write_new_pair,
)


def run(features, reference, output, audit, *, predictions=None, features_only=False,
        config=DEFAULT_CONFIG, calibration=DEFAULT_CALIBRATION):
    if features_only == (predictions is not None):
        raise RuleInputError("choose_predictions_or_features_only")
    features, reference, output, audit, config, calibration = [Path(p).expanduser().resolve()
        for p in (features, reference, output, audit, config, calibration)]
    predictions = Path(predictions).expanduser().resolve() if predictions is not None else None
    inputs = {features, reference, config, calibration}
    if predictions is not None:
        inputs.add(predictions)
    if output == audit or output in inputs or audit in inputs:
        raise RuleInputError("output_conflicts_with_input_or_audit")
    if output.exists() or audit.exists():
        raise RuleInputError("output_or_audit_already_exists")
    started = datetime.now(timezone.utc).isoformat()
    frozen = load_reference(reference, calibration, config)
    feature_rows, feature_headers, feature_hash = read_table(features, ("track_id", *FEATURE_COLUMNS))
    feature_index = {normalize_track_id(row["track_id"]): row for row in feature_rows}
    if features_only:
        originals, headers, original_hash = feature_rows, feature_headers, feature_hash
    else:
        originals, headers, original_hash = read_table(predictions, ("track_id", *PREDICTION_COLUMNS))
    if not originals:
        raise RuleInputError("empty_input_table")
    if set(headers).intersection(OUTPUT_COLUMNS):
        raise RuleInputError("input_columns_conflict_with_output")
    rows = [classify_track(feature_index.get(normalize_track_id(row["track_id"])), row,
                           frozen, features_only=features_only) for row in originals]
    columns = (*headers, *OUTPUT_COLUMNS)
    raw = csv_bytes(rows, columns)
    statuses = dict(Counter(row["decision_status"] for row in rows))
    selected = [row for row in rows if row["s_stage1_selected"] is True]
    report = {
        "audit_version": "clip30_s_labeling_audit_v1", "scorer_version": SCORER_VERSION,
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "rule_version": RULE_VERSION, "label_version": LABEL_VERSION,
        "calibration_version": CALIBRATION_VERSION, "feature_protocol": PROTOCOL,
        "selection_policy": "none" if features_only else "both_predictions_gt_0.50",
        "beginner_upper": frozen.beginner_upper,
        "inputs": {
            "features": {"path": str(features), "rows": len(feature_rows), "sha256": feature_hash},
            "original_rows": {"path": str(features if features_only else predictions),
                              "rows": len(originals), "sha256": original_hash},
            "reference": {"sha256": frozen.sha256, "rows": frozen.rows},
            "config": {"sha256": sha256_bytes(config.read_bytes())},
            "calibration": {"sha256": sha256_bytes(calibration.read_bytes())},
        },
        "counts": {
            "input_rows": len(originals), "decision_status": statuses,
            "decision_reason": dict(Counter(row["decision_reason"] for row in rows)),
            "labels": dict(Counter(row["binary_beginner"] for row in rows if row["binary_beginner"] is not None)),
            "selected_by_numeric_threshold": None if features_only else len(selected),
            "labeled_among_selected": None if features_only else sum(row["decision_status"] == "labeled" for row in selected),
            "hold_among_selected": None if features_only else sum(row["decision_status"] == "hold" for row in selected),
            "selected_hold_reasons": {} if features_only else dict(Counter(row["decision_reason"] for row in selected if row["decision_status"] == "hold")),
            "missing_feature_rows": sum(normalize_track_id(row["track_id"]) not in feature_index for row in originals),
        },
        "output": {"rows": len(rows), "sha256": sha256_bytes(raw), "path": str(output)},
        "original_row_order_and_cell_values_preserved": True,
        "operations": {"difficulty_labeling": True, "reference_refit": False,
                       "threshold_selection": False, "model_training": False, "model_inference": False},
        "code_sha256": {name: sha256_bytes((Path(__file__).parent / name).read_bytes())
                        for name in ("scoring.py", "classify.py")},
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "privacy": "Local-only track-level labels and audit paths; not for public upload.",
    }
    exit_code = 2 if statuses.get("hold", 0) else 0
    report["exit_code"] = exit_code
    write_new_pair(output, raw, audit,
                   (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({"rows": len(rows), "decision_status": statuses,
                      "beginner_upper": frozen.beginner_upper, "exit_code": exit_code}, ensure_ascii=False))
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--predictions", type=Path)
    selection.add_argument("--features-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    args = parser.parse_args(argv)
    try:
        return run(args.features, args.reference, args.output, args.audit,
                   predictions=args.predictions, features_only=args.features_only,
                   config=args.config, calibration=args.calibration)
    except (RuleInputError, OSError, ValueError) as exc:
        print(f"Labeling rejected: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
