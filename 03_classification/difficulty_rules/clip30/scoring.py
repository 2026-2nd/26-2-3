"""Versioned 30-second S scoring with frozen Train-only calibration.

This module labels an audio proxy. It does not fit or run a predictive model.
The legacy full-audio scorer remains unchanged and supplies CSV utilities only.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parent
_legacy_path = ROOT.parent / "difficulty_scoring.py"
_legacy_name = "_team3_clip30_legacy_csv_" + hashlib.sha256(str(_legacy_path).encode()).hexdigest()[:12]
if _legacy_name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_legacy_name, _legacy_path)
    if _spec is None or _spec.loader is None:
        raise RuntimeError("legacy_csv_utilities_unavailable")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_legacy_name] = _module
    _spec.loader.exec_module(_module)
_legacy = sys.modules[_legacy_name]
RuleInputError = _legacy.RuleInputError
finite_number = _legacy.finite_number
normalize_track_id = _legacy.normalize_track_id
read_table = _legacy.read_table
sha256_bytes = _legacy.sha256_bytes

FEATURE_COLUMNS = ("tempo_bpm", "pulse_clarity", "onbeat_support_deficit")
PREDICTION_COLUMNS = ("pred_RandomForest", "pred_XGBoost")
PROTOCOL = "clip30_three_features_v1"
EXTRACTOR_VERSION = "clip30_same_formulas_v1"
RULE_VERSION = "three_feature_equalweight_ecdf_clip30_v1"
LABEL_VERSION = "beginner_binary_clip30_v1"
CALIBRATION_VERSION = "clip30_train_reference_v1"
SCORER_VERSION = "clip30_frozen_s_execution_v1"
SPLITS_SHA256 = "bc260fe4c207e47bb89848a3dc2905c7d16dd977e33b809f363caaa4d21744c3"
DEFAULT_CONFIG = ROOT / "config_30s.json"
DEFAULT_CALIBRATION = ROOT / "calibration_30s.json"
FEATURE_OUTPUT_MAP = {
    "tempo_bpm": "s_tempo_bpm", "pulse_clarity": "s_pulse_clarity",
    "onbeat_support_deficit": "s_onbeat_support_deficit",
    "status": "s_feature_status", "grid_status": "s_grid_status",
    "grid_reason": "s_grid_reason", "reason": "s_feature_reason",
    "feature_protocol": "s_feature_protocol", "extractor_version": "s_extractor_version",
    "duration_seconds": "s_duration_seconds", "n_beats": "s_n_beats",
}
OUTPUT_COLUMNS = (
    *FEATURE_OUTPUT_MAP.values(), "tempo_percentile", "pulse_clarity_percentile",
    "clarity_burden_percentile", "deficit_percentile", "difficulty_score",
    "difficulty_grade", "binary_beginner", "beginner_binary", "decision_status",
    "decision_reason", "s_stage1_selected", "rule_version", "calibration_version",
    "label_version", "reference_sha256", "beginner_upper", "selection_policy",
)


def _frozen_hash(name: str) -> str:
    path = ROOT / "frozen_checks.py"
    spec = importlib.util.spec_from_file_location("_team3_clip30_frozen_checks", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise RuleInputError("frozen_checks_not_available")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = getattr(module, name, None)
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise RuleInputError("invalid_frozen_hash")
    return value


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != _frozen_hash("CONFIG_SHA256"):
        raise RuleInputError("frozen_config_sha256_mismatch")
    try:
        config = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise RuleInputError("invalid_config_json") from exc
    expected = {
        "protocol": PROTOCOL, "extractor_version": EXTRACTOR_VERSION,
        "min_seconds": 25, "max_seconds": 30, "min_beat_marks": 17,
        "regular_fraction_min": .85, "abnormal_gap_fraction_max": .04,
        "rule_version": RULE_VERSION, "label_version": LABEL_VERSION,
        "calibration_version": CALIBRATION_VERSION, "quantile": 1 / 3,
        "stage1_threshold": .5, "feature_columns": list(FEATURE_COLUMNS),
    }
    if any(config.get(name) != value for name, value in expected.items()):
        raise RuleInputError("implementation_config_mismatch")
    return config


def feature_quality_reason(features: Optional[Mapping[str, Any]]) -> Optional[str]:
    if features is None:
        return "missing_feature_row"
    if features.get("feature_protocol") != PROTOCOL:
        return "missing_or_incompatible_feature_protocol"
    if features.get("extractor_version") != EXTRACTOR_VERSION:
        return "missing_or_incompatible_extractor_version"
    if features.get("config_sha256") != _frozen_hash("CONFIG_SHA256"):
        return "missing_or_incompatible_extraction_config"
    if features.get("status") != "ok":
        return "extraction_status_not_ok"
    if features.get("grid_status") != "ok":
        return "grid_status_not_ok"
    duration = finite_number(features.get("duration_seconds"))
    beats = finite_number(features.get("n_beats"))
    if duration is None or not 25 <= duration <= 30:
        return "duration_outside_clip30_contract"
    if beats is None or not beats.is_integer() or beats < 17:
        return "fewer_than_17_beat_marks_or_invalid_count"
    intervals = finite_number(features.get("n_intervals"))
    if intervals is None or not intervals.is_integer() or intervals != beats - 1:
        return "invalid_or_inconsistent_interval_count"
    regular = finite_number(features.get("regular_fraction"))
    abnormal = finite_number(features.get("abnormal_gap_fraction"))
    if (regular is None or abnormal is None or not 0 <= regular <= 1
            or not 0 <= abnormal <= 1):
        return "missing_or_invalid_grid_quality_metrics"
    if regular < .85 or abnormal > .04:
        return "grid_quality_metrics_fail_thresholds"
    values = [finite_number(features.get(name)) for name in FEATURE_COLUMNS]
    if any(value is None for value in values):
        return "missing_or_nonfinite_feature"
    tempo, pulse, deficit = values
    if tempo <= 0 or not -1 <= pulse <= 1 or not 0 <= deficit <= 1:
        return "feature_outside_defined_range"
    return None


@dataclass(frozen=True)
class FrozenReference:
    """In-memory distribution; production callers use the hash-checking loader."""
    tempo_bpm: tuple
    pulse_clarity: tuple
    onbeat_support_deficit: tuple
    beginner_upper: float
    sha256: str
    config_sha256: str = ""

    def __post_init__(self) -> None:
        count = len(self.tempo_bpm)
        if count < 3:
            raise RuleInputError("reference_too_small")
        for name in FEATURE_COLUMNS:
            values = getattr(self, name)
            if (len(values) != count or any(finite_number(v) is None for v in values)
                    or tuple(sorted(values)) != tuple(values)):
                raise RuleInputError("invalid_reference_distribution")
        if finite_number(self.beginner_upper) is None or not 0 <= self.beginner_upper <= 100:
            raise RuleInputError("invalid_beginner_boundary")

    @property
    def rows(self) -> int:
        return len(self.tempo_bpm)


def load_reference(path: Path, calibration: Path = DEFAULT_CALIBRATION,
                   config: Path = DEFAULT_CONFIG) -> FrozenReference:
    load_config(config)
    raw = Path(calibration).read_bytes()
    if sha256_bytes(raw) != _frozen_hash("CALIBRATION_SHA256"):
        raise RuleInputError("frozen_calibration_sha256_mismatch")
    try:
        metadata = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise RuleInputError("invalid_calibration_json") from exc
    expected = {"feature_protocol": PROTOCOL, "extractor_version": EXTRACTOR_VERSION,
                "rule_version": RULE_VERSION, "label_version": LABEL_VERSION,
                "calibration_version": CALIBRATION_VERSION, "fit_split": "train",
                "splits_sha256": SPLITS_SHA256, "quantile": 1 / 3,
                "config_sha256": _frozen_hash("CONFIG_SHA256")}
    if any(metadata.get(name) != value for name, value in expected.items()):
        raise RuleInputError("calibration_contract_mismatch")
    rows, columns, digest = read_table(Path(path), ("track_id", *FEATURE_COLUMNS))
    if digest != metadata.get("reference_sha256"):
        raise RuleInputError("frozen_reference_sha256_mismatch")
    if columns != ("track_id", *FEATURE_COLUMNS) or len(rows) != metadata.get("reference_rows"):
        raise RuleInputError("reference_shape_mismatch")
    distributions = {}
    for name in FEATURE_COLUMNS:
        values = [finite_number(row[name]) for row in rows]
        if any(value is None for value in values):
            raise RuleInputError("nonfinite_reference_value")
        distributions[name] = tuple(sorted(values))
    return FrozenReference(**distributions, beginner_upper=metadata["beginner_upper"],
                           sha256=digest, config_sha256=metadata["config_sha256"])


def ecdf_percentile(sorted_reference: Sequence[float], value: float) -> float:
    number = finite_number(value)
    if number is None or not sorted_reference:
        raise RuleInputError("invalid_ecdf_input")
    return 100 * bisect_right(sorted_reference, number) / len(sorted_reference)


def score_features(features: Mapping[str, Any], reference: FrozenReference) -> dict:
    values = {name: finite_number(features.get(name)) for name in FEATURE_COLUMNS}
    if any(value is None for value in values.values()):
        raise RuleInputError("missing_or_nonfinite_feature")
    p_tempo = ecdf_percentile(reference.tempo_bpm, values["tempo_bpm"])
    p_pulse = ecdf_percentile(reference.pulse_clarity, values["pulse_clarity"])
    p_deficit = ecdf_percentile(reference.onbeat_support_deficit, values["onbeat_support_deficit"])
    score = (p_tempo + 100 - p_pulse + p_deficit) / 3
    beginner = score <= reference.beginner_upper
    return {"tempo_percentile": p_tempo, "pulse_clarity_percentile": p_pulse,
            "clarity_burden_percentile": 100 - p_pulse, "deficit_percentile": p_deficit,
            "difficulty_score": score, "difficulty_grade": "초급" if beginner else "초급X",
            "binary_beginner": "O" if beginner else "X", "beginner_binary": int(beginner)}


def classify_track(features: Optional[Mapping[str, Any]], original: Mapping[str, Any],
                   reference: FrozenReference, *, features_only: bool = False) -> dict:
    """Append a decision while preserving each original cell and its column order."""
    if set(original).intersection(OUTPUT_COLUMNS):
        raise RuleInputError("input_columns_conflict_with_output")
    result = {**original, **{name: None for name in OUTPUT_COLUMNS}}
    if features is not None:
        result.update({target: features.get(source) for source, target in FEATURE_OUTPUT_MAP.items()})
    result.update(rule_version=RULE_VERSION, calibration_version=CALIBRATION_VERSION,
                  label_version=LABEL_VERSION, reference_sha256=reference.sha256,
                  beginner_upper=reference.beginner_upper, decision_status="hold",
                  selection_policy="none" if features_only else "both_predictions_gt_0.50")
    if not features_only:
        predicted = [finite_number(original.get(name)) for name in PREDICTION_COLUMNS]
        if any(value is None for value in predicted):
            result["decision_reason"] = "missing_or_nonfinite_prediction"
            return result
        selected = all(value > .5 for value in predicted)
        result["s_stage1_selected"] = selected
        if "top_both" in original:
            flag = str(original["top_both"]).strip().casefold()
            if flag not in {"true", "false", "1", "0"}:
                result["decision_reason"] = "invalid_stage1_flag"
                return result
            if (flag in {"true", "1"}) != selected:
                result["decision_reason"] = "conflicting_stage1_flag"
                return result
        if not selected:
            result.update(decision_status="not_selected", decision_reason="stage1_not_selected")
            return result
    reason = feature_quality_reason(features)
    if reason:
        result["decision_reason"] = reason
        return result
    result.update(score_features(features, reference))
    result.update(decision_status="labeled", decision_reason="frozen_clip30_s_rule_applied")
    return result


def csv_bytes(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: "" if row.get(name) is None else
                         repr(row[name]) if isinstance(row[name], float) else row[name]
                         for name in columns})
    return stream.getvalue().encode("utf-8-sig")


def write_new_pair(first: Path, first_bytes: bytes, second: Path, second_bytes: bytes) -> None:
    """Create both outputs exclusively; never replace an existing output."""
    if first.resolve() == second.resolve():
        raise RuleInputError("output_paths_must_differ")
    created = []
    try:
        first.parent.mkdir(parents=True, exist_ok=True)
        second.parent.mkdir(parents=True, exist_ok=True)
        with first.open("xb") as first_stream:
            created.append(first)
            with second.open("xb") as second_stream:
                created.append(second)
                first_stream.write(first_bytes)
                first_stream.flush()
                os.fsync(first_stream.fileno())
                second_stream.write(second_bytes)
                second_stream.flush()
                os.fsync(second_stream.fileno())
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
