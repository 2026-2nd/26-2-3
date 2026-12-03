#!/usr/bin/env python3
"""Paired external-cohort comparison; collection labels are not S-rule truth.

Positive class: 1 = beginner O; 0 = beginner X. Track IDs are exact trimmed
strings. Missing predictions and abstentions remain visible and are never 0.
Metric calculation uses the standard library; PNG generation uses matplotlib.
Outputs contain local track-level data and must not be committed by default.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


VALID_PREDICTION_STATUSES = frozenset({"predicted", "labeled"})
ALLOWED_STATUSES = {
    "cnn": VALID_PREDICTION_STATUSES | {"hold", "error"},
    "integrated": VALID_PREDICTION_STATUSES | {"hold", "not_selected", "error"},
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ComparisonError(ValueError):
    """An input violates the explicit comparison contract."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_value(value: Any, field: str) -> int:
    text = str(value).strip()
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise ComparisonError(f"{field}: expected explicit 0/1, got {text!r}") from exc
    if not number.is_finite() or number not in (Decimal(0), Decimal(1)):
        raise ComparisonError(f"{field}: expected explicit 0/1, got {text!r}")
    return int(number)


def bool_value(value: Any, field: str) -> bool:
    text = str(value).strip().lower()
    if text not in {"true", "false"}:
        raise ComparisonError(f"{field}: expected true/false, got {text!r}")
    return text == "true"


def sha_value(value: Any, field: str) -> Optional[str]:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if not SHA256_RE.fullmatch(text):
        raise ComparisonError(f"{field}: expected a 64-character SHA-256")
    return text


def probability_value(value: Any, field: str) -> Optional[float]:
    # Numeric 0 is a valid probability; only None/blank means unavailable.
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise ComparisonError(f"{field}: expected a probability in [0,1]") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ComparisonError(f"{field}: expected a finite probability in [0,1]")
    return number


def read_csv(path: Path, required: Sequence[str]) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if not fields or len(set(fields)) != len(fields):
            raise ComparisonError(f"{path.name}: missing or duplicate CSV headers")
        missing = set(required) - set(fields)
        if missing:
            raise ComparisonError(f"{path.name}: missing columns {sorted(missing)}")
        rows: List[Dict[str, str]] = []
        seen = set()
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ComparisonError(f"{path.name}:{line}: malformed CSV row")
            track_id = row["track_id"].strip()
            if not track_id or track_id in seen:
                raise ComparisonError(f"{path.name}:{line}: empty or duplicate track_id")
            seen.add(track_id)
            row["track_id"] = track_id
            rows.append(row)
    return fields, rows


def load_evaluation(path: Path) -> List[Dict[str, Any]]:
    _, rows = read_csv(path, ["track_id", "collection_label", "label_source", "used_in_rule_development"])
    if not rows:
        raise ComparisonError("Evaluation CSV must contain at least one intended track")
    result = []
    for row in rows:
        track_id = row["track_id"]
        label_source = row["label_source"].strip()
        if not label_source:
            raise ComparisonError(f"{track_id}: label_source must be documented")
        result.append({
            "track_id": track_id,
            "collection_label": binary_value(row["collection_label"], f"{track_id}:collection_label"),
            "label_source": label_source,
            "used_in_rule_development": bool_value(row["used_in_rule_development"], f"{track_id}:used_in_rule_development"),
            "source_sha256": sha_value(row.get("source_sha256"), f"{track_id}:evaluation source_sha256"),
        })
    return result


def load_predictions(path: Path, model: str) -> Dict[str, Dict[str, Any]]:
    required = ["track_id", "decision_status", "source_sha256"]
    if model == "cnn":
        required += ["p_beginner", "predicted_beginner"]
    fields, rows = read_csv(path, required)
    label_fields = [name for name in ("predicted_beginner", "beginner_binary") if name in fields]
    if not label_fields:
        raise ComparisonError(f"{path.name}: expected predicted_beginner or beginner_binary")
    result = {}
    for row in rows:
        track_id = row["track_id"]
        status = row["decision_status"].strip().lower()
        if status not in ALLOWED_STATUSES[model]:
            raise ComparisonError(f"{track_id}:{model}: unknown decision_status {status!r}")
        prediction = None
        probability = None
        ignored_values = False
        if status in VALID_PREDICTION_STATUSES:
            labels = [binary_value(row[name], f"{track_id}:{model}:{name}")
                      for name in label_fields if row[name].strip()]
            if not labels or len(set(labels)) != 1:
                raise ComparisonError(f"{track_id}:{model}: missing or conflicting binary prediction")
            prediction = labels[0]
            probability = probability_value(row.get("p_beginner"), f"{track_id}:{model}:p_beginner")
            if model == "cnn" and probability is None:
                raise ComparisonError(f"{track_id}:cnn: predicted rows need p_beginner")
        else:
            # An abstention remains an abstention even if a source exported a default 0.
            ignored_values = any(row[name].strip() for name in label_fields) or bool(row.get("p_beginner", "").strip())
        result[track_id] = {
            "decision_status": status,
            "prediction": prediction,
            "p_beginner": probability,
            "source_sha256": sha_value(row.get("source_sha256"), f"{track_id}:{model}:source_sha256"),
            "abstention_values_ignored": ignored_values,
        }
    return result


def rank_auc(truth: Sequence[int], probabilities: Sequence[float]) -> Optional[float]:
    positives = sum(truth)
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        return None
    pairs = sorted(zip(probabilities, truth))
    positive_rank_sum = 0.0
    start = 0
    while start < len(pairs):
        end = start + 1
        while end < len(pairs) and pairs[end][0] == pairs[start][0]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        positive_rank_sum += average_rank * sum(label for _, label in pairs[start:end])
        start = end
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def wilson_interval(successes: int, n: int) -> Optional[List[float]]:
    if n == 0:
        return None
    z = 1.959963984540054
    proportion = successes / n
    denominator = 1.0 + z * z / n
    middle = (proportion + z * z / (2 * n)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, middle - half), min(1.0, middle + half)]


def classification_metrics(truth: Sequence[int], predicted: Sequence[int],
                           probabilities: Sequence[Optional[float]]) -> Dict[str, Any]:
    if not (len(truth) == len(predicted) == len(probabilities)):
        raise ComparisonError("Metric input lengths differ")
    matrix = [[0, 0], [0, 0]]
    for actual, estimate in zip(truth, predicted):
        matrix[actual][estimate] += 1
    n = len(truth)
    supports = [sum(matrix[label]) for label in (0, 1)]
    recalls = [matrix[label][label] / supports[label] if supports[label] else None for label in (0, 1)]
    f1s = []
    for label in (0, 1):
        tp = matrix[label][label]
        fp = matrix[1 - label][label]
        fn = matrix[label][1 - label]
        denominator = 2 * tp + fp + fn
        f1s.append(2 * tp / denominator if denominator else 0.0)
    both_classes = all(supports)
    probability_count = sum(value is not None for value in probabilities)
    auc = None
    auc_reason = "requires_both_collection_classes"
    if both_classes:
        if probability_count == n:
            auc = rank_auc(truth, [float(value) for value in probabilities if value is not None])
            auc_reason = "available"
        else:
            auc_reason = "missing_probabilities_on_metric_cohort"
    correct = matrix[0][0] + matrix[1][1]
    return {
        "n": n,
        "class_support": {"0_beginner_x": supports[0], "1_beginner_o": supports[1]},
        "confusion_matrix": matrix,
        "confusion_matrix_order": ["0_beginner_x", "1_beginner_o"],
        "confusion_matrix_axes": "rows=collection_label, columns=prediction",
        "accuracy": correct / n if n else None,
        "accuracy_wilson_95": wilson_interval(correct, n),
        "balanced_accuracy": sum(float(value) for value in recalls) / 2 if both_classes else None,
        "macro_f1": sum(f1s) / 2 if both_classes else None,
        "class_recall": {"0_beginner_x": recalls[0], "1_beginner_o": recalls[1]},
        "class_f1": {"0_beginner_x": f1s[0], "1_beginner_o": f1s[1]} if n else None,
        "two_class_metric_note": "balanced_accuracy and macro_f1 require both collection classes in this report",
        "probability_n": probability_count,
        "roc_auc": auc,
        "roc_auc_status": auc_reason,
    }


def exact_mcnemar(cnn_correct_only: int, integrated_correct_only: int) -> Dict[str, Any]:
    discordant = cnn_correct_only + integrated_correct_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(cnn_correct_only, integrated_correct_only) + 1))
        p_value = min(1.0, 2.0 * (tail / (2 ** discordant)))
    return {"cnn_correct_only": cnn_correct_only, "integrated_correct_only": integrated_correct_only,
            "discordant_n": discordant, "two_sided_exact_p": p_value,
            "note": "paired collection-label disagreement test; no independence or human-difficulty validation claim"}


def compare(evaluation: Sequence[Mapping[str, Any]], cnn: Mapping[str, Mapping[str, Any]],
            integrated: Mapping[str, Mapping[str, Any]], *,
            require_source_hashes: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not evaluation:
        raise ComparisonError("Evaluation cohort is empty")
    expected_ids = {row["track_id"] for row in evaluation}
    if len(expected_ids) != len(evaluation):
        raise ComparisonError("Duplicate evaluation track_id")
    for model, records in (("cnn", cnn), ("integrated", integrated)):
        extra_ids = set(records) - expected_ids
        if extra_ids:
            raise ComparisonError(f"{model}: {len(extra_ids)} prediction IDs are outside the intended evaluation cohort")
    matched = []
    for item in evaluation:
        track_id = item["track_id"]
        records = {"cnn": cnn.get(track_id), "integrated": integrated.get(track_id)}
        hashes = {"evaluation": item.get("source_sha256")}
        hashes.update({model: row.get("source_sha256") if row else None for model, row in records.items()})
        known = {value for value in hashes.values() if value}
        if len(known) > 1:
            raise ComparisonError(f"{track_id}: source_sha256 mismatch; models must use the same audio version")
        if require_source_hashes and (not hashes["evaluation"] or any(row is not None and not hashes[model] for model, row in records.items())):
            raise ComparisonError(f"{track_id}: source_sha256 required for evaluation and each supplied model row")
        if all(hashes.values()):
            version_status = "verified_all_three"
        elif hashes["cnn"] and hashes["integrated"]:
            version_status = "matching_models_only"
        elif sum(bool(value) for value in hashes.values()) >= 2:
            version_status = "partially_verified"
        else:
            version_status = "unknown"
        row = {
            "track_id": track_id,
            "collection_label": item["collection_label"],
            "label_source": item["label_source"],
            "used_in_rule_development": bool(item["used_in_rule_development"]),
            "source_version_status": version_status,
        }
        for model, record in records.items():
            prediction = record["prediction"] if record else None
            row[model + "_decision_status"] = record["decision_status"] if record else "missing"
            row[model + "_predicted_beginner"] = prediction
            row[model + "_p_beginner"] = record["p_beginner"] if record else None
            row[model + "_correct"] = int(prediction == item["collection_label"]) if prediction is not None else None
            row[model + "_abstention_values_ignored"] = bool(record and record["abstention_values_ignored"])
        row["paired_prediction"] = all(row[model + "_predicted_beginner"] is not None for model in ("cnn", "integrated"))
        matched.append(row)
    paired = [row for row in matched if row["paired_prediction"]]
    model_results = {}
    for model in ("cnn", "integrated"):
        available = [row for row in matched if row[model + "_predicted_beginner"] is not None]
        def metrics_for(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            return classification_metrics([row["collection_label"] for row in rows],
                                          [row[model + "_predicted_beginner"] for row in rows],
                                          [row[model + "_p_beginner"] for row in rows])
        model_results[model] = {
            "predicted_n": len(available),
            "intended_n": len(matched),
            "coverage": len(available) / len(matched),
            "status_counts": dict(sorted(Counter(row[model + "_decision_status"] for row in matched).items())),
            "abstention_values_ignored_n": sum(row[model + "_abstention_values_ignored"] for row in matched),
            "individual_available_cohort": metrics_for(available),
            "paired_common_cohort": metrics_for(paired),
        }
    cnn_only = sum(row["cnn_correct"] == 1 and row["integrated_correct"] == 0 for row in paired)
    integrated_only = sum(row["cnn_correct"] == 0 and row["integrated_correct"] == 1 for row in paired)
    prior_used_n = sum(row["used_in_rule_development"] for row in matched)
    paired_unknown_n = sum(row["source_version_status"] != "verified_all_three" for row in paired)
    report = {
        "schema_version": "cnn_integrated_collection_comparison_v1",
        "target": "collection_label",
        "positive_class": "1=beginner O; 0=beginner X",
        "cohort_role": "external exploratory comparison/selection; not an independent final test claim",
        "used_in_rule_development_n": prior_used_n,
        "label_source_counts": dict(sorted(Counter(row["label_source"] for row in matched).items())),
        "intended_n": len(matched),
        "paired_common_n": len(paired),
        "paired_coverage": len(paired) / len(matched),
        "source_version_status_counts": dict(sorted(Counter(row["source_version_status"] for row in matched).items())),
        "paired_without_three_way_source_verification_n": paired_unknown_n,
        "require_source_hashes": require_source_hashes,
        "models": model_results,
        "paired_accuracy_difference_cnn_minus_integrated": (cnn_only - integrated_only) / len(paired) if paired else None,
        "mcnemar": exact_mcnemar(cnn_only, integrated_only) if paired else None,
        "automatic_model_selection": False,
        "limitations": [
            "Collection labels describe the supplied cohort; they are not validated music or human dance difficulty truth.",
            "These metrics compare collection labels, not S-rule self-consistency.",
            "Prior rule-development use and selecting on this cohort preclude an independent final-test interpretation.",
            "Individual available-cohort metrics have different coverage; direct model comparison uses only paired common tracks.",
            "Abstentions and missing predictions are never relabeled beginner X.",
            "Matching file SHA-256 values verify file identity, not equal analysis intervals or independence from training.",
            "Accuracy intervals describe this cohort's binomial sampling uncertainty only; they do not remove selection bias.",
        ],
    }
    return report, matched


def render_figures(report: Mapping[str, Any], directory: Path, plt: Any) -> None:
    names = {"cnn": "CNN", "integrated": "Integrated"}
    for model in ("cnn", "integrated"):
        metrics = report["models"][model]["paired_common_cohort"]
        matrix = metrics["confusion_matrix"]
        fig, axis = plt.subplots(figsize=(5.8, 5.0), constrained_layout=True)
        im = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, report["paired_common_n"]))
        for actual in (0, 1):
            for estimate in (0, 1):
                axis.text(estimate, actual, str(matrix[actual][estimate]), ha="center", va="center", fontsize=18)
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["X (0)", "O (1)"], yticklabels=["X (0)", "O (1)"],
                 xlabel="Predicted group", ylabel="Collection label",
                 title=f"{names[model]} | paired N={report['paired_common_n']}")
        fig.colorbar(im, ax=axis, label="Tracks")
        fig.text(0.5, -0.02, "Exploratory cohort comparison; no independent final-test claim", ha="center", fontsize=8)
        fig.savefig(directory / f"confusion_{model}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    keys = ["accuracy", "balanced_accuracy", "macro_f1"]
    fig, axis = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for offset, model, color in ((-0.19, "cnn", "#3065c4"), (0.19, "integrated", "#098978")):
        metrics = report["models"][model]["paired_common_cohort"]
        positions = [i + offset for i in range(len(keys))]
        values = [metrics[key] for key in keys]
        axis.bar(positions, [value if value is not None else 0.0 for value in values], 0.36, color=color, label=names[model])
        for x, value in zip(positions, values):
            axis.text(x, (value if value is not None else 0.0) + 0.02,
                      f"{value:.3f}" if value is not None else "N/A", ha="center", fontsize=9)
    axis.set(xticks=list(range(len(keys))), xticklabels=["Accuracy", "Balanced accuracy", "Macro F1"],
             ylim=(0, 1.12), ylabel="Score", title=f"Same paired tracks, same collection labels (N={report['paired_common_n']})")
    axis.legend(loc="upper right")
    fig.savefig(directory / "comparison_paired.png", dpi=160)
    plt.close(fig)


def run_comparison(evaluation_path: Path, cnn_path: Path, integrated_path: Path, output_dir: Path,
                   *, require_source_hashes: bool = False, make_plots: bool = True) -> Dict[str, Any]:
    paths = [Path(path).resolve(strict=True) for path in (evaluation_path, cnn_path, integrated_path)]
    output_dir = Path(output_dir).absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise ComparisonError("output-dir must be a new, non-existing directory")
    evaluation = load_evaluation(paths[0])
    cnn = load_predictions(paths[1], "cnn")
    integrated = load_predictions(paths[2], "integrated")
    report, matched = compare(evaluation, cnn, integrated, require_source_hashes=require_source_hashes)
    plt = None
    if make_plots:
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ComparisonError("matplotlib is required for PNG outputs; install requirements or explicitly use --no-plots") from exc
    report["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["input_sha256"] = {name: file_sha256(path) for name, path in zip(("evaluation", "cnn", "integrated"), paths)}
    report["code_sha256"] = file_sha256(Path(__file__))
    report["environment"] = {"python": sys.version.split()[0], "matplotlib": matplotlib.__version__ if make_plots else None}
    report["plots_requested"] = make_plots
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "matched_local.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matched[0]))
        writer.writeheader()
        writer.writerows(matched)
    with (output_dir / "comparison_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    if make_plots:
        render_figures(report, output_dir, plt)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--integrated", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--require-source-hashes", action="store_true",
                        help="Require an audio SHA-256 for every evaluation and supplied prediction row")
    parser.add_argument("--no-plots", action="store_true", help="Explicitly omit PNGs; aggregate and local matched CSV are still saved")
    args = parser.parse_args(argv)
    try:
        report = run_comparison(args.evaluation, args.cnn, args.integrated, args.output_dir,
                                require_source_hashes=args.require_source_hashes, make_plots=not args.no_plots)
    except (ComparisonError, OSError, ValueError) as exc:
        print(f"Comparison stopped: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"intended_n": report["intended_n"], "paired_common_n": report["paired_common_n"],
                      "coverage": {name: info["coverage"] for name, info in report["models"].items()},
                      "automatic_model_selection": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
