"""Audit the saved external30 System A result, not fresh audio/model inference.

Python 3.12, standard library only. Private result/model/reference ZIPs stay local.
The published output contains only cohort aggregates and artifact-level hashes.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import zipfile

SYSTEM = "system_a_rf_xgb_s_clip30_v1"
LABEL = "beginner_binary_clip30_v1"
REFERENCE = "d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7"
CONFIG = "77b51ee87bd0dd468bd7c3c344381700d82b8a4f9902dea38355c0b7e53a1498"
CALIBRATION = "775170a9af64ab68ec3db36d17c0789e3492972e2fde3758683191f1ed3d566e"
MODELS = {
    "RandomForest": "405a602d2244f26fd4ff44a32c298589617b86583472c2d616d4a08fcd2409ef",
    "XGBoost": "9fceedc944b60b045368fad425be84be14b2ab250e192046492d662073ee3a8a",
}
FEATURES = ("tempo_bpm", "pulse_clarity", "onbeat_support_deficit")
BOUNDARY = 39.89769820971866


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_member(archive, name):
    matches = [i for i in archive.infolist() if not i.is_dir()
               and PurePosixPath(i.filename.replace("\\", "/")).name == name]
    require(len(matches) == 1, "Missing or ambiguous ZIP member: " + name)
    return archive.read(matches[0])


def table(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    fields = reader.fieldnames or []
    require(fields and len(fields) == len(set(fields)), "Invalid CSV header")
    rows = list(reader)
    require(all(None not in row and all(v is not None for v in row.values()) for row in rows), "Malformed CSV row")
    return rows


def number(value):
    result = float(value)
    require(math.isfinite(result), "Nonfinite numeric value")
    return result


def flag(value):
    require(value.lower() in ("true", "false"), "Invalid boolean")
    return value.lower() == "true"


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-10)


def aggregate(result_zip, reference_zip, model_zip, repo_root=None):
    with zipfile.ZipFile(reference_zip) as z:
        ref_raw = read_member(z, "reference_30s.csv")
        calibration = read_member(z, "calibration_30s.json")
    require(sha(ref_raw) == REFERENCE and sha(calibration) == CALIBRATION, "Frozen reference/calibration hash mismatch")
    ref_rows = table(ref_raw)
    require(len(ref_rows) == 782 and len({r["track_id"] for r in ref_rows}) == 782, "Invalid frozen reference")
    reference = {k: sorted(number(r[k]) for r in ref_rows) for k in FEATURES}
    require(json.loads(calibration)["beginner_upper"] == BOUNDARY, "Unexpected boundary")
    with zipfile.ZipFile(model_zip) as z:
        for name, digest in MODELS.items():
            require(sha(read_member(z, name + "_final.joblib")) == digest, "Frozen model hash mismatch")
    with zipfile.ZipFile(result_zip) as z:
        raw = read_member(z, "predictions.csv")
        predictions = table(raw)
        evaluation = table(read_member(z, "system_a_evaluation.csv"))
        adapter = table(read_member(z, "integrated_predictions.csv"))
        audit = json.loads(read_member(z, "audit.local.json"))
        run_summary = json.loads(read_member(z, "summary.json"))
        previous_summary = json.loads(read_member(z, "system_a_summary.json"))
    digest = sha(raw)
    require(digest == audit["prediction_csv_sha256"] == run_summary["prediction_csv_sha256"], "Prediction hash mismatch")
    require(audit["system_id"] == SYSTEM and audit["label_version"] == LABEL and audit["audio_scope"] == "clip", "Unexpected run contract")
    require(audit["model_sha256"] == MODELS and audit["reference_sha256"] == REFERENCE and audit["config_sha256"] == CONFIG and audit["calibration_sha256"] == CALIBRATION, "Run artifact hash mismatch")
    require(not any(audit[k] for k in ("ground_truth_used", "model_retrained", "reference_refitted")), "Run not frozen or labels used for inference")
    if repo_root is not None:
        root = Path(repo_root).resolve()
        for relative, expected in audit["source_git_blobs"].items():
            path = (root / relative).resolve()
            require(path.is_relative_to(root), "Source path outside repository")
            content = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            require(blob == expected, "Pinned source blob mismatch: " + relative)
        require(sha((root / "integration/predict_clip30.py").read_bytes()) == audit["integration_code_sha256"], "Integration code SHA-256 mismatch")
        require(sha((root / "integration/system_a_clip30_contract.json").read_bytes()) == audit["contract_sha256"], "Integration contract SHA-256 mismatch")
    require(len(predictions) == len(evaluation) == len(adapter) == 30, "Expected 30 rows in each table")
    require(len({r["track_id"] for r in predictions}) == 30, "Duplicate ID")
    for key in ("audio_sha256", "stage1_pcm_sha256"):
        values = [r[key] for r in predictions]
        require(all(re.fullmatch(r"[0-9a-f]{64}", v) for v in values) and len(set(values)) == 30, "Missing or duplicate input/PCM hash")
    counts = {g: dict.fromkeys(("O", "X", "not_selected", "hold"), 0) for g in ("beginner", "advanced")}
    selected_count = same_pcm_count = scored_count = 0
    max_s_error = 0.0
    for p, e, a in zip(predictions, evaluation, adapter):
        require(p["track_id"] == e["track_id"] == a["track_id"], "Row identity/order mismatch")
        require(p["system_id"] == SYSTEM and p["label_version"] == LABEL and p["reference_sha256"] == REFERENCE and number(p["beginner_upper"]) == BOUNDARY, "Frozen system mismatch")
        require(p["audio_scope"] == "clip" and number(p["stage1_clip_start_seconds"]) == 0 and number(p["stage1_clip_duration_seconds"]) == 30, "Unexpected clip")
        require(p["decision_status"] == e["decision_status"] == a["decision_status"] and p["binary_beginner"] == e["predicted"] and p["beginner_binary"] == a["beginner_binary"] and p["audio_sha256"] == a["source_sha256"], "Derived table mismatch")
        group, status, label = e["cohort"], p["decision_status"], p["binary_beginner"]
        require(group in counts and e["truth"] == ("O" if group == "beginner" else "X"), "Invalid cohort label")
        scores = [number(p[k]) for k in ("pred_RandomForest", "pred_XGBoost")]
        selected = all(v > .5 for v in scores)
        require(selected == flag(p["top_both"]) == flag(p["s_stage1_selected"]), "Gate flag mismatch")
        require(p["stage1_status"] == ("selected" if selected else "not_selected") and selected == (status != "not_selected"), "Gate/status mismatch")
        selected_count += selected
        if selected and p["s_same_pcm"].lower() == "true":
            require(p["stage1_pcm_sha256"] == p["s_pcm_sha256"], "PCM hash mismatch")
            same_pcm_count += 1
        if status == "labeled":
            require(p["s_same_pcm"].lower() == "true" and p["s_clip_start_seconds"] == "0" and number(p["s_duration_seconds"]) == 30, "Analysis window mismatch")
            require(p["s_feature_status"] == p["s_grid_status"] == "ok" and number(p["s_n_beats"]) >= 17 and number(p["s_n_intervals"]) == number(p["s_n_beats"]) - 1 and number(p["s_regular_fraction"]) >= .85 and number(p["s_abnormal_gap_fraction"]) <= .04, "Quality condition mismatch")
            percentiles = [100 * bisect_right(reference[k], number(p["s_" + k])) / 782 for k in FEATURES]
            pt, pp, pd = percentiles
            for field, value in zip(("tempo_percentile", "pulse_clarity_percentile", "deficit_percentile"), percentiles):
                require(close(p[field], value), "ECDF percentile mismatch")
            require(close(p["clarity_burden_percentile"], 100 - pp), "Clarity burden mismatch")
            score = (pt + 100 - pp + pd) / 3
            error = abs(number(p["difficulty_score"]) - score)
            max_s_error = max(max_s_error, error)
            require(error <= 1e-10 and label == ("O" if score <= BOUNDARY else "X"), "S score/decision mismatch")
            require(p["beginner_binary"] == ("1" if label == "O" else "0") and e["correct"] == str(int(label == e["truth"])), "Binary label/correctness mismatch")
            counts[group][label] += 1
            scored_count += 1
        else:
            require(status in ("hold", "not_selected") and not label and not p["beginner_binary"] and not e["correct"], "Invalid abstention")
            counts[group][status] += 1
    b, g = counts["beginner"], counts["advanced"]
    require(sum(b.values()) == sum(g.values()) == 15, "Expected 15 tracks per cohort")
    tp, tn, fp, fn = b["O"], g["X"], g["O"], b["X"]
    n = tp + tn + fp + fn
    require(n and tp + fn and tn + fp, "Missing labeled class")
    status_counts = dict(Counter(r["decision_status"] for r in predictions))
    require(status_counts == audit["decision_status"] == run_summary["decision_status"] and run_summary["rows"] == audit["rows"] == 30, "Run count mismatch")
    require(selected_count == audit["selected"] == run_summary["selected"] and same_pcm_count == audit["same_pcm_selected"] == run_summary["same_pcm_selected"], "Run selection/PCM count mismatch")
    report = {"system_id": SYSTEM, "label_version": LABEL, "n_total": 30, "n_labeled": n,
              "correct_labeled": tp + tn, "incorrect_labeled": fp + fn,
              "coverage": n / 30, "overall_correct_fraction": (tp + tn) / 30,
              "accuracy_labeled_only": (tp + tn) / n,
              "balanced_accuracy_labeled_only": (tp / (tp + fn) + tn / (tn + fp)) / 2,
              "macro_f1_labeled_only": (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2,
              "confusion_matrix_labeled_only_true_rows_pred_columns_X_O": {"X": {"X": tn, "O": fp}, "O": {"X": fn, "O": tp}},
              "by_cohort": counts,
              "verification": {"n_gate_recomputed": 30, "n_s_recomputed": scored_count,
                               "max_s_absolute_error": max_s_error, "n_same_pcm_selected": same_pcm_count,
                               "n_model_artifact_hashes_verified": 2, "reference_and_calibration_hashes_verified": True,
                               "unique_input_file_hashes": 30, "unique_analysis_pcm_hashes": 30,
                               "fresh_audio_inference": False},
              "run_provenance": {k: audit[k] for k in ("python", "platform", "packages", "ffmpeg", "started_at_utc", "finished_at_utc", "contract_sha256", "integration_code_sha256", "model_sha256", "reference_sha256", "config_sha256", "calibration_sha256", "source_git_blobs", "audio_scope", "ground_truth_used", "model_retrained", "reference_refitted")},
              "prediction_csv_sha256": digest,
              "note": "Exploratory selection cohort; collection labels are proxies; abstentions not relabeled X. No CNN paired comparison in this run."}
    for k in ("n_total", "n_labeled", "correct_labeled", "coverage", "overall_correct_fraction", "accuracy_labeled_only", "balanced_accuracy_labeled_only", "macro_f1_labeled_only", "confusion_matrix_labeled_only_true_rows_pred_columns_X_O", "by_cohort"):
        old, new = previous_summary[k], report[k]
        require(close(old, new) if isinstance(new, float) else old == new, "Stored aggregate mismatch: " + k)
    return report


def render_svg(report):
    """Reproducible, anonymized counts; no song-level data or plotting dependencies."""
    b, a = (report["by_cohort"][g] for g in ("beginner", "advanced"))
    groups = [("Beginner cohort", [b["O"], b["X"], b["not_selected"], b["hold"]]),
              ("Advanced cohort", [a["X"], a["O"], a["not_selected"], a["hold"]])]
    colors = ("#157F72", "#C76D55", "#718096", "#B6923C")
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="348" viewBox="0 0 760 348">',
              '<rect width="760" height="348" rx="14" fill="#fff"/>',
              '<g font-family="Arial, sans-serif" fill="#182739">',
              '<text x="26" y="39" font-size="22" font-weight="bold">System A | external 30-song evaluation</text>',
              '<text x="26" y="64" font-size="13" fill="#536579">Collection-label agreement, not validated human dance difficulty</text>']
    for index, (title, values) in enumerate(groups):
        y = 96 + 65 * index
        pieces.append(f'<text x="26" y="{y+21}" font-size="14">{title}</text>')
        x = 190
        for value, color in zip(values, colors):
            w = 35 * value
            if value:
                pieces.append(f'<rect x="{x}" y="{y}" width="{w}" height="32" fill="{color}"/>')
                pieces.append(f'<text x="{x+w/2}" y="{y+21}" text-anchor="middle" fill="white" font-size="14" font-weight="bold">{value}</text>')
            x += w
    x = 26
    for title, color, step in zip(("Agreement", "Disagreement", "Not selected", "Hold"), colors, (138, 150, 146, 90)):
        pieces.extend((f'<rect x="{x}" y="218" width="13" height="13" rx="2" fill="{color}"/>',
                       f'<text x="{x+19}" y="229" font-size="12">{title}</text>'))
        x += step
    pieces += ['<line x1="26" x2="734" y1="251" y2="251" stroke="#DCE3E8"/>',
               f'<text x="26" y="278" font-size="14" font-weight="bold">Overall agreement: {100*report["overall_correct_fraction"]:.2f}% ({report["correct_labeled"]}/30)</text>',
               f'<text x="26" y="300" font-size="14">Coverage: {100*report["coverage"]:.2f}% ({report["n_labeled"]}/30) | Labeled-only accuracy: {100*report["accuracy_labeled_only"]:.2f}%</text>',
               '<text x="26" y="325" font-size="12" fill="#536579">Abstentions are not classified as X. Selection cohort, not an independent final test.</text>', '</g></svg>']
    return "\n".join(pieces) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-zip", required=True, type=Path)
    parser.add_argument("--reference-zip", required=True, type=Path)
    parser.add_argument("--model-zip", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, help="Optional byte-level verification against the checked-out frozen source")
    parser.add_argument("--output-dir", required=True, type=Path, help="New local output directory")
    args = parser.parse_args()
    report = aggregate(args.result_zip, args.reference_zip, args.model_zip, args.repo_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "system_a_external30.svg").write_text(render_svg(report), encoding="utf-8")
    print(json.dumps({"rows": report["n_total"], "labeled": report["n_labeled"], "correct": report["correct_labeled"], "verified": report["verification"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
