"""System A clip30 v1: frozen regression gate plus frozen 30-second S rule.

The old integration remains executable. Neither model nor S calibration is fitted.
Both stages receive the identical decoded analysis window, checked by SHA-256.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT_PATH = HERE / "system_a_clip30_contract.json"
CONTRACT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
STAGE2 = CONTRACT["stage2"]
CLIP30 = ROOT / "03_classification" / "difficulty_rules" / "clip30"
DEFAULT_REFERENCE = CLIP30 / "local_only" / "reference_30s.csv"
SYSTEM_ID = CONTRACT["system_id"]


def verify_sources():
    for relative, expected in CONTRACT["additional_source_git_blobs"].items():
        raw = (ROOT / relative).read_bytes()
        actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Source changed; review clip30 integration contract: {relative}")


verify_sources()
import predict as previous


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


features30 = load_module("_team3_system_a_clip30_features", CLIP30 / "features.py")
scorer30 = load_module("_team3_system_a_clip30_scoring", CLIP30 / "scoring.py")
if (features30.SR != previous.fma.SR or features30.SR != CONTRACT["audio"]["sample_rate"]
        or features30.MIN_MARKS != STAGE2["minimum_detected_beats"]
        or scorer30.PROTOCOL != STAGE2["feature_protocol"]
        or scorer30.EXTRACTOR_VERSION != STAGE2["extractor_version"]
        or scorer30.RULE_VERSION != STAGE2["rule_version"]
        or scorer30.LABEL_VERSION != STAGE2["label_version"]
        or scorer30.CALIBRATION_VERSION != STAGE2["calibration_version"]):
    raise ValueError("Incompatible clip30 module contract")

ROW_COLUMNS = [
    "system_id", "track_id", "audio_sha256", "duration_seconds", "audio_scope",
    "stage1_clip_start_seconds", "stage1_clip_duration_seconds", "stage1_pcm_sha256",
    "stage1_status", "stage1_reason", *previous.FEATURES, *scorer30.PREDICTION_COLUMNS,
    "top_both", "s_detected_bpm", "s_pcm_sha256", "s_clip_start_seconds",
    "s_n_intervals", "s_regular_fraction", "s_abnormal_gap_fraction", "s_same_pcm",
    *scorer30.OUTPUT_COLUMNS,
]
assert len(ROW_COLUMNS) == len(set(ROW_COLUMNS))


def load_reference(path):
    ref = scorer30.load_reference(path)
    if (ref.rows != STAGE2["reference_rows"] or ref.sha256 != STAGE2["reference_sha256"]
            or ref.beginner_upper != STAGE2["beginner_upper"]
            or ref.config_sha256 != STAGE2["config_sha256"]
            or previous.sha256(CLIP30 / "calibration_30s.json") != STAGE2["calibration_sha256"]):
        raise ValueError("Unexpected frozen clip30 reference or calibration")
    return ref


def blank_row(track_id, audio_scope, reference):
    row = dict.fromkeys(ROW_COLUMNS)
    row.update(system_id=SYSTEM_ID, track_id=track_id, audio_scope=audio_scope,
               stage1_status="hold", decision_status="hold", decision_reason="stage1_unavailable",
               rule_version=scorer30.RULE_VERSION, calibration_version=scorer30.CALIBRATION_VERSION,
               label_version=scorer30.LABEL_VERSION, reference_sha256=reference.sha256,
               beginner_upper=reference.beginner_upper, selection_policy="both_predictions_gt_0.50")
    return row


def analyze_track(track_id, audio, models, reference, *, audio_scope):
    row = blank_row(track_id, audio_scope, reference)
    detail = {"track_id": track_id, "audio_path": str(audio)}
    try:
        if audio_scope not in {"full", "clip"}:
            raise ValueError("invalid_audio_scope")
        before = previous.sha256(audio)
        row["audio_sha256"] = before
        y, _ = previous.legacy.decode_audio(audio)
        row["duration_seconds"] = len(y) / previous.fma.SR
        if audio_scope == "clip" and row["duration_seconds"] > CONTRACT["audio"]["clip_max_source_seconds"]:
            raise ValueError("clip_source_too_long_use_explicit_full_scope")
        values, info = previous.stage1_features(y)
        row.update(values, **info)
        preds = previous.predict_features(values, models)
        selected = all(v > previous.CONTRACT["stage1"]["threshold"] for v in preds.values())
        row.update(preds, top_both=selected, stage1_status="selected" if selected else "not_selected",
                   stage1_reason="fixed_rf_xgb_and_gate")
        rule_features = None
        if selected:
            try:
                rule_features = features30.extract_array(y, audio_scope=audio_scope)
                row.update(s_detected_bpm=rule_features.get("detected_bpm"),
                           s_pcm_sha256=rule_features.get("pcm_sha256"),
                           s_clip_start_seconds=rule_features.get("segment_start_seconds"),
                           s_n_intervals=rule_features.get("n_intervals"),
                           s_regular_fraction=rule_features.get("regular_fraction"),
                           s_abnormal_gap_fraction=rule_features.get("abnormal_gap_fraction"))
                row["s_same_pcm"] = bool(row["s_pcm_sha256"] and
                    row["s_pcm_sha256"] == row["stage1_pcm_sha256"] and
                    row["s_clip_start_seconds"] == row["stage1_clip_start_seconds"] and
                    rule_features.get("duration_seconds") == row["stage1_clip_duration_seconds"])
                if not row["s_same_pcm"]:
                    rule_features = dict(rule_features, status="hold", reason="stage_window_mismatch")
            except Exception as exc:
                detail["stage2_error"] = f"{type(exc).__name__}: {exc}"
                rule_features = {"status": "error", "grid_status": "not_evaluated",
                                 "reason": "extraction_failed"}
        result = scorer30.classify_track(rule_features, {"track_id": track_id, **preds, "top_both": selected}, reference)
        row.update(result)
        if selected and row["s_same_pcm"] is False:
            row["decision_reason"] = "stage_window_mismatch"
        if previous.sha256(audio) != before:
            raise ValueError("source_changed_during_analysis")
    except Exception as exc:
        detail["error"] = f"{type(exc).__name__}: {exc}"
        reason = ("audio_not_found" if isinstance(exc, FileNotFoundError) else
                  exc.reason if isinstance(exc, previous.legacy.AudioDecodeError) else
                  str(exc) if isinstance(exc, ValueError) and str(exc) in {
                      "short_audio_less_than_25s", "nonfinite_pcm", "silent_or_nearly_silent",
                      "source_changed_during_analysis", "nonfinite_model_prediction",
                      "nonfinite_original_features", "nonfinite_new_features", "invalid_audio_scope",
                      "clip_source_too_long_use_explicit_full_scope"} else "analysis_failed")
        input_audit = {key: row[key] for key in ("audio_sha256", "duration_seconds")}
        row = blank_row(track_id, audio_scope, reference)
        row.update(input_audit, stage1_reason=reason, decision_reason=reason)
    return row, detail


def run(jobs, model_dir, reference_path, output, *, audio_scope):
    verify_sources()
    previous.verify_sources()
    reference = load_reference(reference_path)
    models = previous.load_models(model_dir)
    previous.legacy._librosa()
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True,
                            check=True, timeout=10).stdout.splitlines()[0]
    if output.is_relative_to(ROOT) and not (output.is_relative_to(HERE / "local_only") or output.is_relative_to(ROOT / "local_inputs")):
        raise ValueError("Use integration/local_only/ or local_inputs/ for private results inside repository")
    if output.exists():
        raise ValueError("Output directory already exists; choose a new local run")
    if not jobs:
        raise ValueError("No audio jobs")
    started = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True, exist_ok=False)
    rows, details = [], []
    for track_id, path in jobs:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            row, detail = analyze_track(track_id, path, models, reference, audio_scope=audio_scope)
        if recorded:
            detail["warnings"] = [f"{w.category.__name__}: {w.message}" for w in recorded]
        rows.append(row)
        details.append(detail)
        print(f"[{len(rows)}/{len(jobs)}] {track_id}: {row['decision_status']} {row['binary_beginner'] or ''}", flush=True)
    result_path = output / "predictions.csv"
    with result_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ROW_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    counts = dict(Counter(row["decision_status"] for row in rows))
    selected = [row for row in rows if row["top_both"] is True]
    summary = {"system_id": SYSTEM_ID, "label_version": STAGE2["label_version"],
               "rows": len(rows), "decision_status": counts,
               "labels": dict(Counter(row["binary_beginner"] for row in rows if row["binary_beginner"] is not None)),
               "coverage": counts.get("labeled", 0) / len(rows), "selected": len(selected),
               "labeled_among_selected": sum(row["decision_status"] == "labeled" for row in selected),
               "hold_among_selected": sum(row["decision_status"] == "hold" for row in selected),
               "same_pcm_selected": sum(row["s_same_pcm"] is True for row in selected),
               "prediction_csv_sha256": previous.sha256(result_path)}
    audit = {**summary, "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
             "python": platform.python_version(), "platform": platform.platform(), "packages": previous.package_versions(),
             "ffmpeg": ffmpeg, "contract_sha256": previous.sha256(CONTRACT_PATH),
             "integration_code_sha256": previous.sha256(Path(__file__)),
             "model_sha256": {n: previous.CONTRACT["models"][n]["sha256"] for n in previous.MODEL_NAMES},
             "reference_sha256": reference.sha256, "config_sha256": reference.config_sha256,
             "calibration_sha256": STAGE2["calibration_sha256"],
             "source_git_blobs": {**previous.CONTRACT["source_git_blobs"], **CONTRACT["additional_source_git_blobs"]},
             "audio_scope": audio_scope, "details": details, "ground_truth_used": False,
             "model_retrained": False, "reference_refitted": False}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "audit.local.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 2 if counts.get("hold", 0) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--track-id", default="track_001")
    parser.add_argument("--audio-scope", required=True, choices=("full", "clip"))
    parser.add_argument("--model-dir", type=Path, default=previous.DEFAULT_MODEL_DIR)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        jobs = (previous.read_manifest(args.manifest.resolve()) if args.manifest else
                [(previous.scorer.normalize_track_id(args.track_id), args.audio.expanduser().resolve())])
        return run(jobs, args.model_dir.resolve(), args.reference.resolve(), args.output_dir.resolve(), audio_scope=args.audio_scope)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"System A clip30 preflight rejected: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
