"""Re-aggregate the frozen System A vs CNN 30-track cohort. Standard library only.

The private original-MP3/PCM mapping bridges System A's pre-cut WAV and CNN's
original MP3. Never compare a WAV file hash with an MP3 file hash. No audio
inference, fitting, threshold adjustment or per-track public output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

BASE = "c2d8a2b5520f9bff6bb44d359dcee559f54d0bef"
INPUT_SHA256 = {
    "system_a_zip": "4b5478587831e746647b5ffbafe8d608781b2ff1a5093c6a0f0a18d10fb19d60",
    "cnn_csv": "8d2d581abb75854e73aa7df684d2834213422eb51f76022cb7933d913c48dc8b",
    "mapping_csv": "f6c1378348fc9d7fd2da24799ad4fced4763178e4393c1b110373bc11fac0850",
    "beginner_zip": "9ab54387d1f6b44fded3bd99e64389d07c837b08334657014cad533d6f335586",
    "advanced_zip": "7a084045415c31a1484216655cb4f0cb25b0e29172a4060db50686a850425cbd",
}
A_PRED_SHA = "673aa80fae648ef482e320d6518a554cd1815bf7920907091ee75bf52930e77f"
CNN_SHA = "1730a962e7c3095bd5effc3a19562351432f57b027d888249561490e16dc37d9"
REFERENCE_SHA = "d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7"
CONTRACT_SHA = "a05de3c9098a0a911b63556d3f3eb3dd07d3b55f3078910004e9c3b208990e02"
MODELS = {"RandomForest": "405a602d2244f26fd4ff44a32c298589617b86583472c2d616d4a08fcd2409ef",
          "XGBoost": "9fceedc944b60b045368fad425be84be14b2ab250e192046492d662073ee3a8a"}
SYSTEM = "system_a_rf_xgb_s_clip30_v1"
LABEL = "beginner_binary_clip30_v1"
BOUNDARY = 39.89769820971866


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_bytes(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), "Invalid CSV header")
    rows = list(reader)
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows), "Malformed CSV")
    return rows


def unique_index(rows, key):
    index = {r[key]: r for r in rows}
    require(len(index) == len(rows) and all(index), "Missing or duplicate " + key)
    return index


def zip_member(z, name):
    matches = [i for i in z.infolist() if i.filename.replace("\\", "/") == name]
    require(len(matches) == 1, "Missing or duplicate ZIP member")
    return z.read(matches[0])


def finite(value):
    x = float(value)
    require(math.isfinite(x), "Nonfinite number")
    return x


def valid_hash(h):
    return bool(re.fullmatch(r"[0-9a-f]{64}", h))


def metrics(rows, key):
    labeled = [r for r in rows if r[key] in ("X", "O")]
    cm = {a: {b: sum(r["truth"] == a and r[key] == b for r in labeled) for b in ("X", "O")} for a in ("X", "O")}
    correct = cm["X"]["X"] + cm["O"]["O"]
    recalls, f1s = [], []
    for k, other in (("X", "O"), ("O", "X")):
        tp, fn, fp = cm[k][k], cm[k][other], cm[other][k]
        recalls.append(tp / (tp + fn) if tp + fn else None)
        f1s.append(2 * tp / (2 * tp + fn + fp) if 2 * tp + fn + fp else None)
    n, nl = len(rows), len(labeled)
    return {"n": n, "labeled": nl, "correct": correct, "incorrect": nl - correct,
            "abstained": n - nl, "coverage": nl / n if n else None,
            "overall_correct_fraction": correct / n if n else None,
            "accuracy_labeled_only": correct / nl if nl else None,
            "balanced_accuracy_labeled_only": sum(recalls) / 2 if None not in recalls else None,
            "macro_f1_labeled_only": sum(f1s) / 2 if None not in f1s else None,
            "confusion_matrix_labeled_true_rows_pred_cols_X_O": cm}


def exact_mcnemar(a_only, cnn_only):
    n = a_only + cnn_only
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, cnn_only) + 1)) / 2**n) if n else 1.0


def paired(rows):
    require(all(r["a"] in ("O", "X") and r["cnn"] in ("O", "X") for r in rows), "Paired McNemar requires both predictions")
    tab = Counter((r["a"] == r["truth"], r["cnn"] == r["truth"]) for r in rows)
    agree = sum(r["a"] == r["cnn"] for r in rows)
    return {"n": len(rows), "both_correct": tab[True, True], "a_correct_only": tab[True, False],
            "cnn_correct_only": tab[False, True], "both_incorrect": tab[False, False],
            "same_label": agree, "agreement_rate": agree / len(rows),
            "exact_mcnemar_two_sided_p": exact_mcnemar(tab[True, False], tab[False, True])}


def auc(rows):
    o, x = [r["p_cnn"] for r in rows if r["truth"] == "O"], [r["p_cnn"] for r in rows if r["truth"] == "X"]
    return sum((a > b) + 0.5 * (a == b) for a in o for b in x) / (len(o) * len(x))


def verify_and_aggregate(paths):
    verified = {k: file_hash(paths[k]) for k in INPUT_SHA256}
    require(verified == INPUT_SHA256, "Frozen private input SHA-256 mismatch; do not mix runs")
    mapping = csv_bytes(Path(paths["mapping_csv"]).read_bytes())
    cnn_rows = csv_bytes(Path(paths["cnn_csv"]).read_bytes())
    with zipfile.ZipFile(paths["system_a_zip"]) as z:
        raw = zip_member(z, "system_a_run01/predictions.csv")
        a_rows = csv_bytes(raw)
        audit = json.loads(zip_member(z, "system_a_run01/audit.local.json"))
        a_eval = csv_bytes(zip_member(z, "system_a_evaluation/system_a_evaluation.csv"))
        old_summary = json.loads(zip_member(z, "system_a_evaluation/system_a_summary.json"))
    require(digest(raw) == A_PRED_SHA == audit["prediction_csv_sha256"], "System A predictions hash mismatch")
    require(audit["system_id"] == SYSTEM and audit["label_version"] == LABEL and audit["rows"] == 30, "System A run mismatch")
    require(audit["contract_sha256"] == CONTRACT_SHA and audit["reference_sha256"] == REFERENCE_SHA and audit["model_sha256"] == MODELS, "System A artifact provenance mismatch")
    require(audit["audio_scope"] == "clip" and all(audit[k] is False for k in ("ground_truth_used", "model_retrained", "reference_refitted")), "Unexpected System A run settings")
    require(len(mapping) == len(cnn_rows) == len(a_rows) == len(a_eval) == 30, "Expected 30 rows per input")
    m = unique_index(mapping, "track_id")
    a = unique_index(a_rows, "track_id")
    old = unique_index(a_eval, "track_id")
    c = unique_index(cnn_rows, "source_sha256")
    unique_index(cnn_rows, "track_id")
    require(set(m) == set(a) == set(old), "System A IDs differ from mapping")
    require(set(c) == {r["original_sha256"] for r in mapping}, "Original MP3 sets differ")
    require(Counter((r["cohort"], r["truth"]) for r in mapping) == {("beginner", "O"): 15, ("advanced", "X"): 15}, "Unexpected collection labels")
    for field in ("original_sha256", "pcm_sha256"):
        require(len(unique_index(mapping, field)) == 30 and all(valid_hash(r[field]) for r in mapping), "Invalid/duplicate mapping hash")
    require(len(unique_index(cnn_rows, "pcm_sha256")) == 30 and len(unique_index(a_rows, "stage1_pcm_sha256")) == 30, "Duplicate model input PCM")
    # Verify the actual original MP3 members used by the mapping (no extraction).
    for cohort, kind in (("beginner", "beginner_zip"), ("advanced", "advanced_zip")):
        with zipfile.ZipFile(paths[kind]) as z:
            for r in mapping:
                if r["cohort"] == cohort:
                    require(digest(zip_member(z, r["original_member"].replace("\\", "/"))) == r["original_sha256"], "Original MP3 member hash mismatch")
    rows = []
    for tid, ref in m.items():
        ar, cr, ev = a[tid], c[ref["original_sha256"]], old[tid]
        require(ar["stage1_pcm_sha256"] == ref["pcm_sha256"] == cr["pcm_sha256"], "A/CNN PCM mismatch")
        require(ar["system_id"] == SYSTEM and ar["label_version"] == LABEL and ar["reference_sha256"] == REFERENCE_SHA, "A row provenance mismatch")
        require(ar["audio_scope"] == "clip" and finite(ar["stage1_clip_start_seconds"]) == 0 and finite(ar["stage1_clip_duration_seconds"]) == 30 and finite(ref["clip_duration"]) == 30, "Expected pre-cut 30-second input")
        require(int(finite(ref["start_seconds"])) == max(0, math.floor(finite(ref["source_duration"]) / 2) - 15), "Original clip start mismatch")
        selected = finite(ar["pred_RandomForest"]) > 0.5 and finite(ar["pred_XGBoost"]) > 0.5
        require(ar["top_both"] in ("True", "False") and selected == (ar["top_both"] == "True"), "A gate mismatch")
        status, label = ar["decision_status"], ar["binary_beginner"]
        require(status in ("labeled", "not_selected", "hold") and selected == (status != "not_selected"), "A status mismatch")
        if status == "labeled":
            require(ar["s_same_pcm"] == "True" and ar["s_pcm_sha256"] == ref["pcm_sha256"], "A stage-2 PCM mismatch")
            require(finite(ar["beginner_upper"]) == BOUNDARY, "A threshold changed")
            require(label == ("O" if finite(ar["difficulty_score"]) <= BOUNDARY else "X"), "A S label mismatch")
        else:
            require(not label, "Abstention must have blank label")
        require(ev["truth"] == ref["truth"] and ev["cohort"] == ref["cohort"] and ev["decision_status"] == status and ev["predicted"] == label, "A archived evaluation mismatch")
        p = finite(cr["p_beginner"])
        require(0 <= p <= 1 and cr["predicted_beginner"] == str(int(p >= 0.5)), "CNN threshold mismatch")
        require(cr["model_sha256"] == CNN_SHA and cr["decision_status"] == "predicted", "CNN prediction provenance mismatch")
        rows.append({"truth": ref["truth"], "cohort": ref["cohort"], "a": label, "a_status": status, "cnn": "O" if p >= 0.5 else "X", "p_cnn": p})
    common = [r for r in rows if r["a_status"] == "labeled"]
    abstained = [r for r in rows if r["a_status"] != "labeled"]
    overall = {k: metrics(rows, k) for k in ("a", "cnn")}
    common_metrics = {k: metrics(common, k) for k in ("a", "cnn")}
    require(overall["a"]["correct"] == old_summary["correct_labeled"] == 14 and overall["a"]["labeled"] == old_summary["n_labeled"] == 23 and overall["cnn"]["correct"] == 11, "Archived counts differ")
    require(math.isclose(auc(rows), 0.4, abs_tol=1e-12), "Archived CNN AUC differs")
    report = {
        "comparison_id": "a_vs_cnn_paired30_v1", "base_commit": BASE,
        "scope": "exploratory selection cohort; collection labels are proxies, not expert truth or independent test",
        "verification": {"n": 30, "original_mp3_member_hash_matches": 30, "original_mp3_matches_via_private_mapping": 30,
                         "same_analysis_pcm_hash_matches": 30, "unique_original_mp3": 30, "unique_analysis_pcm": 30,
                         "a_gate_rechecked": 30, "a_s_label_rechecked": len(common), "a_stage1_stage2_pcm_matches": len(common),
                         "cnn_checkpoint_hash_field_matches": 30, "cnn_threshold_rechecked": 30,
                         "input_files_sha256": verified, "a_predictions_csv_sha256": A_PRED_SHA,
                         "a_models_sha256_from_audit": MODELS, "a_reference_sha256_from_audit": REFERENCE_SHA,
                         "cnn_checkpoint_sha256_from_prediction_rows": CNN_SHA,
                         "new_audio_decode": False, "new_model_inference": False, "model_training_or_tuning": False},
        "thresholds": {"a_gate": "RF > 0.50 AND XGB > 0.50", "a_beginner_upper_inclusive": BOUNDARY, "cnn_beginner_probability_min_inclusive": 0.5},
        "overall": overall, "common_labeled": common_metrics, "paired_common": paired(common),
        "cnn_on_a_abstentions": metrics(abstained, "cnn"),
        "a_status_counts": dict(Counter(r["a_status"] for r in rows)),
        "cnn_overall_roc_auc_collection_labels": auc(rows),
        "by_collection_cohort": {g: {k: metrics([r for r in rows if r["cohort"] == g], k) for k in ("a", "cnn")} for g in ("beginner", "advanced")},
        "note": "Full-cohort correct fraction is correct / 30, with abstentions neither counted correct nor reclassified X. Common 23 are selected by A; conditional comparison cannot estimate independent population accuracy. McNemar is descriptive/exploratory.",
        "python": sys.version.split()[0],
    }
    return report


def render_svg(report):
    # Aggregate counts only, no individual track labels or hashes.
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 450" role="img" aria-label="Paired 30-track comparison">',
             '<rect width="840" height="450" rx="14" fill="#ffffff"/>',
             '<g font-family="Arial, sans-serif" fill="#172334">',
             '<text x="30" y="36" font-size="24" font-weight="bold">System A vs CNN | same PCM</text>',
             '<text x="30" y="62" font-size="14" fill="#475569">Collection-label agreement, exploratory cohort (not independent test)</text>']
    colors = {"correct": "#167b72", "incorrect": "#9aa8b8", "abstained": "#dfc59a"}
    for title, key, y0 in (("All 30 tracks", "overall", 105), ("Common 23 tracks labeled by System A", "common_labeled", 260)):
        parts.append(f'<text x="30" y="{y0}" font-size="17" font-weight="bold">{title}</text>')
        for i, (model, name) in enumerate((("a", "System A"), ("cnn", "CNN"))):
            r = report[key][model]; y = y0 + 20 + i * 46; x = 145
            parts.append(f'<text x="30" y="{y+22}" font-size="15">{name}</text>')
            for k in colors:
                n = r[k]
                if not n:
                    continue
                w = 520 * n / r["n"]
                parts.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="32" fill="{colors[k]}"/>')
                parts.append(f'<text x="{x+w/2:.3f}" y="{y+22}" text-anchor="middle" font-size="14" fill="{"#ffffff" if k=="correct" else "#172334"}">{n}</text>')
                x += w
            parts.append(f'<text x="685" y="{y+22}" font-size="15" font-weight="bold">{r["overall_correct_fraction"]:.1%}</text>')
    for i, (k, label) in enumerate((("correct", "Correct"), ("incorrect", "Incorrect"), ("abstained", "No decision"))):
        x = 30 + i*160
        parts.append(f'<rect x="{x}" y="409" width="14" height="14" fill="{colors[k]}"/><text x="{x+21}" y="421" font-size="14">{label}</text>')
    parts.append('</g></svg>\n')
    return '\n'.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in INPUT_SHA256:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        require(not args.output_dir.exists(), "Choose new output directory")
        report = verify_and_aggregate(vars(args))
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "figures").mkdir()
        (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (args.output_dir / "figures/paired30.svg").write_text(render_svg(report), encoding="utf-8")
        print(json.dumps({"verified_pcm": report["verification"]["same_analysis_pcm_hash_matches"], "overall": report["overall"], "paired_common": report["paired_common"]}, indent=2))
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
