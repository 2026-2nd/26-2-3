"""Execute the frozen three-feature S rule; this module does not train a model.

Production callers should obtain the reference with ``load_reference``. Its
801 rows and exact SHA-256 are fixed by the existing rule specification.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple


SCORER_VERSION = "frozen_s_binary_execution_v1"
FEATURE_PROTOCOL = "legacy_full_audio"
FEATURE_COLUMNS = ("tempo_bpm", "pulse_clarity", "onbeat_support_deficit")
PREDICTION_COLUMNS = ("pred_RandomForest", "pred_XGBoost")
RULE_VERSION = "three_feature_equalweight_ecdf_v1"
CALIBRATION_VERSION = "v2_100_demo_801_reference"
LABEL_VERSION = "beginner_binary_v1"
REFERENCE_ROWS = 801
REFERENCE_SHA256 = "e1f04a0215f04a53518c54d8f53d0d0f8f578330868b62afa79b43c0926dcd01"
CONFIG_SHA256 = "90aabb168c3e8522a95a5682c8cdb764239c457b905c670a06a654c2315cdc1b"
BEGINNER_UPPER = 40.31072270772645
STAGE1_THRESHOLD = 0.50
DEFAULT_CONFIG = Path(__file__).resolve().parent / "specification" / "rule_config.json"

FEATURE_OUTPUT_MAP = {
    "tempo_bpm": "s_tempo_bpm", "pulse_clarity": "s_pulse_clarity",
    "onbeat_support_deficit": "s_onbeat_support_deficit",
    "status": "s_feature_status", "grid_status": "s_grid_status",
    "grid_reason": "s_grid_reason", "reason": "s_feature_reason",
    "feature_protocol": "s_feature_protocol",
}
# These columns are appended after every original prediction-table column.
OUTPUT_COLUMNS = (
    *FEATURE_OUTPUT_MAP.values(),
    "tempo_percentile", "pulse_clarity_percentile", "clarity_burden_percentile",
    "deficit_percentile", "difficulty_score", "difficulty_grade",
    "binary_beginner", "beginner_binary", "decision_status", "decision_reason",
    "rule_version", "calibration_version", "label_version", "reference_sha256",
)


class RuleInputError(ValueError):
    """An invalid input contract; messages are generic machine-readable codes."""


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def normalize_track_id(value: Any) -> str:
    """Use exactly the extractor's CSV-string normalization for join keys."""
    if value is None or isinstance(value, bool):
        raise RuleInputError("invalid_track_id")
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null", "inf", "+inf", "-inf"}:
        raise RuleInputError("invalid_track_id")
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", text):
        return str(int(text.split(".", 1)[0]))
    return text


def finite_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def read_table(path: Path, required: Sequence[str]) -> Tuple[list, tuple, str]:
    """Read one immutable byte snapshot; reject ambiguous IDs or CSV structure."""
    raw = Path(path).read_bytes()
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        headers = tuple(reader.fieldnames or ())
        if (not headers or any(not name for name in headers)
                or len(set(headers)) != len(headers)):
            raise RuleInputError("missing_or_duplicate_csv_headers")
        if not set(required).issubset(headers):
            raise RuleInputError("missing_required_csv_columns")
        rows, seen = [], set()
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise RuleInputError("malformed_csv_row")
            key = normalize_track_id(row["track_id"])
            if key in seen:
                raise RuleInputError("duplicate_normalized_track_id")
            seen.add(key)
            rows.append(row)
    except (UnicodeError, csv.Error) as exc:
        raise RuleInputError("invalid_utf8_or_csv") from exc
    return rows, headers, sha256_bytes(raw)


def load_rule_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Require the previously published config bytes; do not silently retune."""
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != CONFIG_SHA256:
        raise RuleInputError("frozen_config_sha256_mismatch")
    config = json.loads(raw.decode("utf-8"))
    # The byte guard already covers every field; these assertions document the
    # execution contract and protect against an accidental implementation drift.
    checks = (
        config["rule_version"] == RULE_VERSION,
        config["calibration_version"] == CALIBRATION_VERSION,
        config["label_version"] == LABEL_VERSION,
        config["protocol"] == FEATURE_PROTOCOL,
        tuple(config["input_features"]) == FEATURE_COLUMNS,
        config["reference"]["rows"] == REFERENCE_ROWS,
        config["reference"]["sha256"] == REFERENCE_SHA256,
        config["classification"]["beginner_upper"] == BEGINNER_UPPER,
        config["stage1"]["score_threshold"] == STAGE1_THRESHOLD,
    )
    if not all(checks):
        raise RuleInputError("implementation_config_mismatch")
    return config


@dataclass(frozen=True)
class FrozenReference:
    """Sorted reference columns. Use ``load_reference`` for actual music inputs."""

    tempo_bpm: tuple
    pulse_clarity: tuple
    onbeat_support_deficit: tuple
    sha256: str = REFERENCE_SHA256

    def __post_init__(self) -> None:
        for name in FEATURE_COLUMNS:
            values = getattr(self, name)
            if (len(values) != REFERENCE_ROWS
                    or any(finite_number(value) is None for value in values)
                    or tuple(sorted(values)) != tuple(values)):
                raise RuleInputError("invalid_reference_distribution")


def load_reference(path: Path) -> FrozenReference:
    """Load the original 801-row file, including an exact byte-hash check."""
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != REFERENCE_SHA256:
        raise RuleInputError("frozen_reference_sha256_mismatch")
    # Parse these same bytes rather than reopening a possibly changed file.
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if tuple(reader.fieldnames or ()) != ("track_id", *FEATURE_COLUMNS):
        raise RuleInputError("reference_columns_mismatch")
    rows = list(reader)
    if len(rows) != REFERENCE_ROWS:
        raise RuleInputError("reference_row_count_mismatch")
    if len({normalize_track_id(row["track_id"]) for row in rows}) != REFERENCE_ROWS:
        raise RuleInputError("duplicate_reference_track_id")
    columns = {}
    for name in FEATURE_COLUMNS:
        values = [finite_number(row[name]) for row in rows]
        if any(value is None for value in values):
            raise RuleInputError("nonfinite_reference_value")
        columns[name] = tuple(sorted(values))
    return FrozenReference(**columns)


def ecdf_percentile(sorted_reference: Sequence[float], value: float) -> float:
    """Inclusive ECDF with the original multiplication/division order."""
    number = finite_number(value)
    if number is None or len(sorted_reference) != REFERENCE_ROWS:
        raise RuleInputError("invalid_ecdf_input")
    return 100 * bisect_right(sorted_reference, number) / REFERENCE_ROWS


def classify_score(score: float) -> Tuple[str, str, int]:
    """Classify the unrounded S value; O/X remains the existing text contract."""
    value = finite_number(score)
    if value is None:
        raise RuleInputError("nonfinite_score")
    return ("초급", "O", 1) if value <= BEGINNER_UPPER else ("초급X", "X", 0)


def score_features(features: Mapping[str, Any], reference: FrozenReference) -> dict:
    """Calculate S only, without implying stage-1 eligibility or human validity."""
    values = {name: finite_number(features.get(name)) for name in FEATURE_COLUMNS}
    if any(value is None for value in values.values()):
        raise RuleInputError("missing_or_nonfinite_feature")
    p_tempo = ecdf_percentile(reference.tempo_bpm, values["tempo_bpm"])
    p_pulse = ecdf_percentile(reference.pulse_clarity, values["pulse_clarity"])
    p_deficit = ecdf_percentile(reference.onbeat_support_deficit,
                               values["onbeat_support_deficit"])
    # Do not regroup this expression or use the rounded display value to label.
    score = (p_tempo + 100 - p_pulse + p_deficit) / 3
    grade, ox, numeric = classify_score(score)
    return {
        "tempo_percentile": p_tempo,
        "pulse_clarity_percentile": p_pulse,
        "clarity_burden_percentile": 100 - p_pulse,
        "deficit_percentile": p_deficit,
        "difficulty_score": score,
        "difficulty_grade": grade,
        "binary_beginner": ox,
        "beginner_binary": numeric,
    }


def classify_track(features: Optional[Mapping[str, Any]], predictions: Mapping[str, Any],
                   reference: FrozenReference) -> dict:
    """Preserve a prediction row and append its decision; missing labels are None."""
    if set(predictions).intersection(OUTPUT_COLUMNS):
        raise RuleInputError("prediction_columns_conflict_with_output")
    result = {**predictions, **{name: None for name in OUTPUT_COLUMNS}}
    if features is not None:
        for source, target in FEATURE_OUTPUT_MAP.items():
            result[target] = features.get(source)
    result.update(rule_version=RULE_VERSION, calibration_version=CALIBRATION_VERSION,
                  label_version=LABEL_VERSION, reference_sha256=reference.sha256,
                  decision_status="hold")
    predicted = [finite_number(predictions.get(name)) for name in PREDICTION_COLUMNS]
    if any(value is None for value in predicted):
        result["decision_reason"] = "missing_or_nonfinite_prediction"
        return result
    selected = all(value > STAGE1_THRESHOLD for value in predicted)
    if "top_both" in predictions:
        flag = str(predictions["top_both"]).strip().casefold()
        if flag not in {"true", "false", "1", "0"}:
            result["decision_reason"] = "invalid_stage1_flag"
            return result
        if (flag in {"true", "1"}) != selected:
            result["decision_reason"] = "conflicting_stage1_flag"
            return result
    if not selected:
        result.update(decision_status="not_selected", decision_reason="stage1_not_selected")
        return result
    if features is None:
        result["decision_reason"] = "missing_feature_row"
        return result
    if features.get("status") != "ok":
        result["decision_reason"] = "extraction_status_not_ok"
        return result
    if features.get("grid_status") != "ok":
        result["decision_reason"] = "grid_status_not_ok"
        return result
    if features.get("feature_protocol") != FEATURE_PROTOCOL:
        result["decision_reason"] = "missing_or_incompatible_feature_protocol"
        return result
    if any(finite_number(features.get(name)) is None for name in FEATURE_COLUMNS):
        result["decision_reason"] = "missing_or_nonfinite_feature"
        return result
    result.update(score_features(features, reference))
    result.update(decision_status="labeled", decision_reason="fixed_s_rule_applied")
    return result
