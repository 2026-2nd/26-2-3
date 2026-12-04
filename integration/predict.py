"""System A: frozen RF + XGBoost, then the existing full-audio S rule.

No fitting, calibration, audio editing or ground-truth labels are used here.
All track-level outputs and input artifacts stay local.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as metadata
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
CONTRACT = json.loads((HERE / "system_a_contract.json").read_text(encoding="utf-8"))
RULES = ROOT / "03_classification" / "difficulty_rules"
MODEL_NAMES = ("RandomForest", "XGBoost")
FEATURES_15 = CONTRACT["features_15"]
FLAGS = CONTRACT["missing_flags"]
FEATURES = [*FEATURES_15, *FLAGS]
SYSTEM_ID = CONTRACT["system_id"]
DEFAULT_MODEL_DIR = ROOT / "models" / CONTRACT["model_run"]
DEFAULT_REFERENCE = RULES / "specification" / "local_only" / "reference_801.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sources() -> None:
    for relative, expected in CONTRACT["source_git_blobs"].items():
        raw = (ROOT / relative).read_bytes()
        actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Source changed; review contract before running: {relative}")


# Check original source bytes before importing (no alternative feature definitions).
verify_sources()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(RULES))
import difficulty_scoring as scorer
import extract_features_15 as fma
import feature_extraction as legacy
import joblib
import numpy as np
import pandas as pd

if list(fma.FEATURES) != FEATURES_15 or fma.SR != legacy.SR or fma.SR != 22050:
    raise ValueError("Incompatible existing feature extractor contract")
if (scorer.STAGE1_THRESHOLD != CONTRACT["stage1"]["threshold"]
        or scorer.BEGINNER_UPPER != CONTRACT["stage2"]["beginner_upper"]
        or scorer.REFERENCE_SHA256 != CONTRACT["stage2"]["reference_sha256"]
        or scorer.CONFIG_SHA256 != CONTRACT["stage2"]["config_sha256"]):
    raise ValueError("Incompatible existing score contract")

ROW_COLUMNS = [
    "system_id", "track_id", "audio_sha256", "duration_seconds",
    "stage1_clip_start_seconds", "stage1_clip_duration_seconds", "stage1_pcm_sha256",
    "stage1_status", "stage1_reason", *FEATURES,
    *scorer.PREDICTION_COLUMNS, "top_both", "s_n_beats", "s_detected_bpm", "s_pcm_sha256",
    *scorer.OUTPUT_COLUMNS,
]


def finite(value):
    return scorer.finite_number(value)


def center_clip(y: np.ndarray):
    """Use the FMA central-window convention on the decoded full audio.

    FMA creation used integer start seconds and compressed-stream copying;
    here the start is based on decoded duration and PCM slicing. No normalization.
    """
    sr = fma.SR
    if len(y) < fma.original.MIN_SEC * sr:
        raise ValueError("short_audio_less_than_25s")
    if not np.isfinite(y).all():
        raise ValueError("nonfinite_pcm")
    start_sec = max(0, int((len(y) / sr) // 2) - 15) if len(y) > 30 * sr else 0
    clip = y[start_sec * sr:start_sec * sr + 30 * sr]
    return clip, start_sec


def stage1_features(y: np.ndarray):
    """Reuse the two original extractors on the same central mono PCM window."""
    clip, start = center_clip(y)
    values = fma.original.values(clip)
    if not np.isfinite(values[2:]).all():
        raise ValueError("nonfinite_original_features")
    if np.isfinite(values[0]) and not 55 <= values[0] <= 200:
        values[0] = values[1] = np.nan
    new = fma.new_values(clip)
    if not np.isfinite(list(new.values())).all():
        raise ValueError("nonfinite_new_features")
    features = {k: finite(v) for k, v in zip(fma.FEATURES_13, values)}
    features.update({k: finite(v) for k, v in new.items()})
    features.update({flag: int(features[src] is None) for flag, src in FLAGS.items()})
    return features, {"stage1_clip_start_seconds": start,
                      "stage1_clip_duration_seconds": len(clip) / fma.SR,
                      "stage1_pcm_sha256": hashlib.sha256(clip.astype("<f4", copy=False).tobytes()).hexdigest()}


def model_package_version(name):
    """Check the actual XGBoost import, not its distribution name.

    Both xgboost-cpu and xgboost expose the xgboost Python module.
    """
    if name == "xgboost":
        import xgboost
        return xgboost.__version__
    return metadata.version(name)


def load_models(model_dir: Path):
    """Only deserialize the two trusted, hash-pinned team artifacts."""
    for name, expected in CONTRACT["model_package_versions"].items():
        try:
            actual = model_package_version(name)
        except ImportError as exc:
            raise ValueError(f"{name} is unavailable; use the pinned environment") from exc
        if actual != expected:
            raise ValueError(f"{name} version must be {expected}; found {actual}; use the pinned environment")
    paths = {n: model_dir / CONTRACT["models"][n]["filename"] for n in MODEL_NAMES}
    for n, path in paths.items():
        if sha256(path) != CONTRACT["models"][n]["sha256"]:
            raise ValueError(f"Frozen model hash mismatch: {n}")
    models = {}
    for n, path in paths.items():
        bundle = joblib.load(path)
        if (bundle["run"] != CONTRACT["model_run"] or list(bundle["features"]) != FEATURES
                or bundle["model"].n_features_in_ != len(FEATURES)):
            raise ValueError(f"Unexpected model metadata: {n}")
        models[n] = bundle["model"]
    return models


def predict_features(features, models):
    frame = pd.DataFrame([{k: features[k] for k in FEATURES}], columns=FEATURES).astype(float)
    predictions = {f"pred_{n}": finite(models[n].predict(frame)[0]) for n in MODEL_NAMES}
    if any(v is None for v in predictions.values()):
        raise ValueError("nonfinite_model_prediction")
    return predictions


def analyze_track(track_id: str, audio: Path, models, reference):
    """Return one result for every input, retaining holds and non-selections."""
    row = {key: None for key in ROW_COLUMNS}
    row.update(system_id=SYSTEM_ID, track_id=track_id, stage1_status="hold",
               decision_status="hold", decision_reason="stage1_unavailable")
    detail = {"track_id": track_id, "audio_path": str(audio)}
    try:
        before = sha256(audio)
        row["audio_sha256"] = before
        y, full_pcm_sha = legacy.decode_audio(audio)
        row["duration_seconds"] = len(y) / legacy.SR
        features, info = stage1_features(y)
        row.update(features, **info)
        preds = predict_features(features, models)
        selected = all(value > scorer.STAGE1_THRESHOLD for value in preds.values())
        row.update(preds, top_both=selected, stage1_status="selected" if selected else "not_selected",
                   stage1_reason="fixed_rf_xgb_and_gate")
        rule_features = None
        if selected:
            try:
                rule_features = legacy.extract_array(y)
                row.update(s_n_beats=rule_features.get("n_beats"),
                           s_detected_bpm=rule_features.get("detected_bpm"), s_pcm_sha256=full_pcm_sha)
            except Exception as exc:
                detail["stage2_error"] = f"{type(exc).__name__}: {exc}"
                rule_features = {"status": "error", "grid_status": "not_evaluated", "reason": "extraction_failed"}
        result = scorer.classify_track(rule_features, {"track_id": track_id, **preds, "top_both": selected}, reference)
        row.update(result)
        if sha256(audio) != before:
            raise ValueError("source_changed_during_analysis")
    except Exception as exc:
        # Keep input audit information but invalidate any unverified prediction.
        detail["error"] = f"{type(exc).__name__}: {exc}"
        reason = ("audio_not_found" if isinstance(exc, FileNotFoundError) else
                  exc.reason if isinstance(exc, legacy.AudioDecodeError) else
                  str(exc) if isinstance(exc, ValueError) and str(exc) in {
                      "short_audio_less_than_25s", "nonfinite_pcm", "silent_or_nearly_silent",
                      "source_changed_during_analysis", "nonfinite_model_prediction",
                      "nonfinite_original_features", "nonfinite_new_features"} else "analysis_failed")
        input_audit = {k: row[k] for k in ("audio_sha256", "duration_seconds")}
        row = {key: None for key in ROW_COLUMNS}
        row.update(input_audit, system_id=SYSTEM_ID, track_id=track_id, stage1_status="hold",
                   stage1_reason=reason, decision_status="hold", decision_reason=reason)
    return row, detail


def read_manifest(path: Path):
    rows, headers, _ = scorer.read_table(path, ("track_id", "audio_path"))
    if set(headers) != {"track_id", "audio_path"} or not rows:
        raise ValueError("Manifest must contain only track_id,audio_path and at least one row")
    jobs = []
    for row in rows:
        if not row["audio_path"].strip():
            raise ValueError("empty_audio_path")
        audio = Path(row["audio_path"]).expanduser()
        if not audio.is_absolute():
            audio = path.parent / audio
        jobs.append((scorer.normalize_track_id(row["track_id"]), audio.resolve()))
    return jobs


def package_versions():
    result = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "joblib", "librosa", "numba", "llvmlite", "soundfile"):
        try:
            result[name] = model_package_version(name)
        except ImportError:
            result[name] = None
    # Keep the runtime module version separate from the installed wheel name.
    for distribution in ("xgboost", "xgboost-cpu"):
        try:
            result[f"distribution:{distribution}"] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            result[f"distribution:{distribution}"] = None
    return result


def run(jobs, model_dir: Path, reference_path: Path, output: Path):
    # Check dependencies and frozen artifacts before writing output.
    scorer.load_rule_config()
    reference = scorer.load_reference(reference_path)
    models = load_models(model_dir)
    legacy._librosa()
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True,
                            check=True, timeout=10).stdout.splitlines()[0]
    if output.is_relative_to(ROOT) and not (output.is_relative_to(HERE / "local_only") or output.is_relative_to(ROOT / "local_inputs")):
        raise ValueError("Use integration/local_only/ or local_inputs/ for private results inside the repository")
    if output.exists():
        raise ValueError("Output directory already exists; choose a new local run")
    started = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True, exist_ok=False)
    rows, details = [], []
    for track_id, path in jobs:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            row, detail = analyze_track(track_id, path, models, reference)
        if recorded:
            detail["warnings"] = [f"{x.category.__name__}: {x.message}" for x in recorded]
        rows.append(row)
        details.append(detail)
        print(f"[{len(rows)}/{len(jobs)}] {track_id}: {row['decision_status']} {row['binary_beginner'] or ''}", flush=True)
    result_path = output / "predictions.csv"
    with result_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ROW_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    counts = dict(Counter(row["decision_status"] for row in rows))
    summary = {"system_id": SYSTEM_ID, "rows": len(rows), "decision_status": counts,
               "labels": dict(Counter(row["binary_beginner"] for row in rows if row["binary_beginner"] is not None)),
               "coverage": counts.get("labeled", 0) / len(rows),
               "prediction_csv_sha256": sha256(result_path)}
    audit = {**summary, "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
             "python": platform.python_version(), "platform": platform.platform(), "packages": package_versions(),
             "ffmpeg": ffmpeg, "contract_sha256": sha256(HERE / "system_a_contract.json"),
             "integration_code_sha256": sha256(Path(__file__)),
             "model_sha256": {n: CONTRACT["models"][n]["sha256"] for n in MODEL_NAMES},
             "reference_sha256": reference.sha256, "source_git_blobs": CONTRACT["source_git_blobs"],
             "details": details, "ground_truth_used": False, "model_retrained": False}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "audit.local.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    # Non-selection is a valid outcome, hold means at least one unavailable decision.
    return 2 if counts.get("hold", 0) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--track-id", default="track_001")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        jobs = (read_manifest(args.manifest.resolve()) if args.manifest else
                [(scorer.normalize_track_id(args.track_id), args.audio.expanduser().resolve())])
        return run(jobs, args.model_dir.resolve(), args.reference.resolve(), args.output_dir.resolve())
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"System A preflight rejected: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
