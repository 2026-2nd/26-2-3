"""Verify S arithmetic against the unchanged historical 100-row saved result.

This is a calculation-parity check, not model fitting, inference, audio
extraction, stage-1 selection, or human-difficulty validation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform

from difficulty_scoring import (
    DEFAULT_CONFIG, FEATURE_COLUMNS, REFERENCE_SHA256, RULE_VERSION,
    CALIBRATION_VERSION, LABEL_VERSION, SCORER_VERSION,
    RuleInputError, load_reference, load_rule_config, normalize_track_id,
    read_table, score_features,
)

SAVED_RESULT_SHA256 = "f7b6a18f218e8b4a3477332e8c367df106e8dbd5afd567dd6e7b87cae66093a9"
TOLERANCE = 1e-12


def verify(reference, saved_results, output):
    reference, saved_results, output = [Path(p).expanduser().resolve()
                                        for p in (reference, saved_results, output)]
    if output in {reference, saved_results, DEFAULT_CONFIG.resolve()} or output.exists():
        raise RuleInputError("parity_output_exists_or_conflicts_with_input")
    load_rule_config()
    frozen = load_reference(reference)
    required = ("track_id", *FEATURE_COLUMNS, "tempo_percentile",
                "clarity_burden_percentile", "deficit_percentile", "score", "numeric_grade")
    rows, _, saved_hash = read_table(saved_results, required)
    if saved_hash != SAVED_RESULT_SHA256 or len(rows) != 100:
        raise RuleInputError("historical_100_result_hash_or_row_count_mismatch")
    reference_rows, _, reference_hash = read_table(reference, ("track_id", *FEATURE_COLUMNS))
    if reference_hash != REFERENCE_SHA256:
        raise RuleInputError("reference_changed_during_parity_check")
    overlap = len({normalize_track_id(r["track_id"]) for r in rows}
                  & {normalize_track_id(r["track_id"]) for r in reference_rows})
    max_errors = {"difficulty_score": 0.0, "tempo_percentile": 0.0,
                  "clarity_burden_percentile": 0.0, "deficit_percentile": 0.0}
    mapping = {"초급": "초급", "중급": "초급X", "고급": "초급X"}
    labels, original_labels, mismatches = Counter(), Counter(), 0
    for row in rows:
        result = score_features(row, frozen)
        for name in max_errors:
            original_name = "score" if name == "difficulty_score" else name
            expected = float(row[original_name])
            if not math.isfinite(expected):
                raise RuleInputError("nonfinite_historical_score")
            max_errors[name] = max(max_errors[name], abs(result[name] - expected))
        expected_grade = mapping[row["numeric_grade"]]
        mismatches += result["difficulty_grade"] != expected_grade
        labels[result["difficulty_grade"]] += 1
        original_labels[row["numeric_grade"]] += 1
    passed = overlap == 0 and mismatches == 0 and all(v <= TOLERANCE for v in max_errors.values())
    report = {
        "verification_kind": "historical_saved_input_calculation_parity_only",
        "passed": passed,
        "reference_rows": len(reference_rows), "saved_rows": len(rows),
        "reference_sha256": reference_hash, "saved_result_sha256": saved_hash,
        "reference_and_saved_id_overlap": overlap,
        "max_absolute_errors": max_errors, "numeric_tolerance": TOLERANCE,
        "binary_label_mismatches": mismatches,
        "original_three_class_counts": dict(original_labels),
        "binary_counts": dict(labels),
        "scorer_version": SCORER_VERSION, "rule_version": RULE_VERSION,
        "calibration_version": CALIBRATION_VERSION, "label_version": LABEL_VERSION,
        "python": platform.python_version(),
        "not_performed": ["model_training", "model_inference", "audio_extraction",
                          "stage1_selection_validation", "human_difficulty_validation"],
    }
    payload = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--saved-results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        return verify(args.reference, args.saved_results, args.output)
    except (OSError, RuleInputError, KeyError, ValueError):
        print("Parity input rejected or local file access failed; existing files were not overwritten.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
