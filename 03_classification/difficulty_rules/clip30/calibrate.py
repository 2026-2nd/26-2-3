"""Fit the 30-second ECDF reference and 1/3 S quantile on the fixed Train only."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scoring import (
    CALIBRATION_VERSION, DEFAULT_CONFIG, EXTRACTOR_VERSION, FEATURE_COLUMNS,
    LABEL_VERSION, PROTOCOL, RULE_VERSION, SPLITS_SHA256, FrozenReference,
    RuleInputError, csv_bytes, feature_quality_reason, finite_number, load_config,
    normalize_track_id, read_table, score_features, sha256_bytes, write_new_pair,
)


def linear_quantile(values, q):
    if not values or not 0 <= q <= 1:
        raise RuleInputError("invalid_quantile_input")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    difference = ordered[upper] - ordered[lower]
    return (ordered[upper] - difference * (1 - fraction) if fraction >= .5
            else ordered[lower] + difference * fraction)


def build_reference(feature_rows, split_rows):
    """Pure construction helper; the public CLI separately enforces split bytes."""
    split_index = {normalize_track_id(row["track_id"]): row["split"].strip().casefold()
                   for row in split_rows}
    if len(split_index) != len(split_rows):
        raise RuleInputError("duplicate_split_id")
    allowed_splits = {"train", "validation", "test"}
    if any(value not in allowed_splits for value in split_index.values()):
        raise RuleInputError("unknown_split_name")
    seen, reference_rows, reasons = set(), [], Counter()
    available = Counter()
    for row in feature_rows:
        key = normalize_track_id(row["track_id"])
        if key in seen:
            raise RuleInputError("duplicate_feature_id")
        seen.add(key)
        if key not in split_index:
            raise RuleInputError("feature_id_missing_from_fixed_splits")
        split = split_index[key]
        available[split] += 1
        if split != "train":
            continue  # Never inspect non-Train feature values for calibration.
        reason = feature_quality_reason(row)
        if reason:
            reasons[reason] += 1
            continue
        reference_rows.append({"track_id": key, **{name: finite_number(row[name])
                                                   for name in FEATURE_COLUMNS}})
    reference_rows.sort(key=lambda row: int(row["track_id"]))
    raw = csv_bytes(reference_rows, ("track_id", *FEATURE_COLUMNS))
    provisional = FrozenReference(**{name: tuple(sorted(row[name] for row in reference_rows))
                                     for name in FEATURE_COLUMNS},
                                  beginner_upper=50., sha256=sha256_bytes(raw))
    scores = [score_features(row, provisional)["difficulty_score"] for row in reference_rows]
    cutoff = linear_quantile(scores, 1 / 3)
    report = {
        "available_feature_rows_by_split": dict(available),
        "train_reference_rows": len(reference_rows),
        "train_rejected_by_reason": dict(reasons),
        "validation_rows_used": 0, "test_rows_used": 0,
        "train_reference_beginner_o": sum(value <= cutoff for value in scores),
        "train_reference_beginner_x": sum(value > cutoff for value in scores),
    }
    return raw, cutoff, report


def run(features, splits, reference_out, calibration_out, config=DEFAULT_CONFIG):
    features, splits, reference_out, calibration_out, config = [Path(p).expanduser().resolve()
                                                               for p in (features, splits, reference_out, calibration_out, config)]
    inputs = {features, splits, config}
    if reference_out == calibration_out or reference_out in inputs or calibration_out in inputs:
        raise RuleInputError("output_conflicts_with_input")
    if reference_out.exists() or calibration_out.exists():
        raise RuleInputError("output_already_exists")
    load_config(config)
    split_rows, _, split_hash = read_table(splits, ("track_id", "split"))
    if split_hash != SPLITS_SHA256 or len(split_rows) != 5258:
        raise RuleInputError("fixed_splits_sha256_or_count_mismatch")
    feature_rows, _, feature_hash = read_table(features, ("track_id", *FEATURE_COLUMNS))
    raw, cutoff, counts = build_reference(feature_rows, split_rows)
    metadata = {
        "artifact_type": "frozen_clip30_train_calibration",
        "calibration_version": CALIBRATION_VERSION, "rule_version": RULE_VERSION,
        "label_version": LABEL_VERSION, "feature_protocol": PROTOCOL,
        "extractor_version": EXTRACTOR_VERSION, "fit_split": "train",
        "splits_sha256": split_hash, "source_features_sha256": feature_hash,
        "source_features_rows": len(feature_rows), "config_sha256": sha256_bytes(config.read_bytes()),
        "reference_sha256": sha256_bytes(raw), "reference_rows": counts["train_reference_rows"],
        "reference_columns": ["track_id", *FEATURE_COLUMNS],
        "quantile": 1 / 3, "quantile_method": "linear",
        "beginner_upper": cutoff,
        "score_formula": "(P_tempo + 100 - P_pulse + P_deficit) / 3",
        "percentile_formula": "100 * count(reference_feature <= value) / reference_rows",
        "counts": counts,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_after_creation": True,
        "interpretation": "Train-derived rule calibration, not human difficulty validation.",
    }
    metadata_bytes = (json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    write_new_pair(reference_out, raw, calibration_out, metadata_bytes)
    print(json.dumps({"reference_rows": metadata["reference_rows"], "beginner_upper": cutoff,
                      "reference_sha256": metadata["reference_sha256"],
                      "calibration_sha256": sha256_bytes(metadata_bytes), "fit_split": "train"}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--reference-out", type=Path, required=True)
    parser.add_argument("--calibration-out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    try:
        return run(args.features, args.splits, args.reference_out, args.calibration_out, args.config)
    except (RuleInputError, OSError, ValueError) as exc:
        print(f"Calibration rejected: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
