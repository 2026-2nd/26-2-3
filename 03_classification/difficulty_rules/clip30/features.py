"""Same acoustic formulas, explicit 25--30 second scope, new sample-size QC.

The old 97-mark rule remains unchanged in ../feature_extraction.py. Its beat
tracking implementation and all three numerical feature formulas are reused.
Seventeen marks is a provisional engineering minimum, not a human difficulty
threshold and not proof of two eight-count phrases.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config_30s.json"
LEGACY_PATH = ROOT.parent / "feature_extraction.py"
LEGACY_SHA256 = "392648b36437ffcdaf95f8a7cab826db67e8207a446ed77462cfce11e4545e8a"
if hashlib.sha256(LEGACY_PATH.read_bytes()).hexdigest() != LEGACY_SHA256:
    raise RuntimeError("legacy_extractor_changed_review_30s_compatibility")
_spec = importlib.util.spec_from_file_location("team3_clip30_legacy_extractor", LEGACY_PATH)
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)

SR, HOP = legacy.SR, legacy.HOP
FEATURE_COLUMNS = legacy.FEATURE_COLUMNS
FEATURE_PROTOCOL = "clip30_three_features_v1"
EXTRACTOR_VERSION = "clip30_same_formulas_v1"
MIN_MARKS = 17
MIN_SECONDS, MAX_SECONDS, CLIP_MAX_SOURCE_SECONDS = 25, 30, 31
REGULAR_MIN, ABNORMAL_MAX = .85, .04
OUTPUT_COLUMNS = (
    "track_id", *FEATURE_COLUMNS, "status", "grid_status", "grid_reason", "reason",
    "detected_bpm", "n_beats", "n_intervals", "regular_fraction",
    "abnormal_gap_fraction", "beat_span_seconds", "duration_seconds",
    "source_duration_seconds", "segment_start_seconds", "audio_scope",
    "pcm_sha256", "source_pcm_sha256", "feature_protocol", "extractor_version",
    "config_sha256", "legacy_grid_status_same_clip", "legacy_grid_reason_same_clip",
)


def check_config() -> str:
    raw = CONFIG_PATH.read_bytes()
    cfg = json.loads(raw)
    if not (
        cfg["protocol"] == FEATURE_PROTOCOL
        and cfg["extractor_version"] == EXTRACTOR_VERSION
        and tuple(cfg["feature_columns"]) == FEATURE_COLUMNS
        and cfg["min_seconds"] == MIN_SECONDS and cfg["max_seconds"] == MAX_SECONDS
        and cfg["min_beat_marks"] == MIN_MARKS
        and cfg["regular_fraction_min"] == REGULAR_MIN
        and cfg["abnormal_gap_fraction_max"] == ABNORMAL_MAX
        and cfg["source_scope"]["clip_max_seconds"] == CLIP_MAX_SOURCE_SECONDS
        and cfg["source_scope"]["full_center"] == "max(0,floor(duration/2)-15)"
    ):
        raise ValueError("extractor_config_mismatch")
    return hashlib.sha256(raw).hexdigest()


def _base() -> dict:
    result = {key: None for key in OUTPUT_COLUMNS}
    result.update(
        track_id="", status="hold", grid_status="not_evaluated", grid_reason="",
        reason="", pcm_sha256="", source_pcm_sha256="",
        feature_protocol=FEATURE_PROTOCOL, extractor_version=EXTRACTOR_VERSION,
        config_sha256=check_config(),
    )
    return result


def grid_quality(beats: np.ndarray) -> dict:
    """Old interval checks; only the minimum number of marks changes."""
    beats = np.asarray(beats)
    gaps = np.diff(beats)
    result = dict(
        n_beats=int(len(beats)), n_intervals=int(len(gaps)),
        regular_fraction=None, abnormal_gap_fraction=None,
        beat_span_seconds=float((beats[-1] - beats[0]) * HOP / SR) if len(beats) > 1 else 0.,
        grid_status="ok", grid_reason="",
        legacy_grid_status_same_clip="ok", legacy_grid_reason_same_clip="",
    )
    if len(gaps) and np.any(gaps <= 0):
        result.update(grid_status="hold", grid_reason="nonincreasing_beat_marks")
    if len(gaps) and np.all(gaps > 0):
        median = np.median(gaps)
        result["regular_fraction"] = float(np.mean(abs(gaps - median) <= max(2, median * .20)))
        result["abnormal_gap_fraction"] = float(np.mean((gaps < median * .65) | (gaps > median * 1.55)))
    if len(beats) < MIN_MARKS:
        result.update(grid_status="hold", grid_reason="fewer_than_17_beat_marks")
    elif result["regular_fraction"] is None or result["regular_fraction"] < REGULAR_MIN or result["abnormal_gap_fraction"] > ABNORMAL_MAX:
        result.update(grid_status="hold", grid_reason="irregular_detected_grid")
    if len(beats) < 97:
        result.update(legacy_grid_status_same_clip="hold", legacy_grid_reason_same_clip="fewer_than_97_beat_marks")
    elif result["grid_status"] != "ok":
        result.update(legacy_grid_status_same_clip="hold", legacy_grid_reason_same_clip=result["grid_reason"])
    return result


def _grid_and_deficit(y: np.ndarray, librosa) -> dict:
    # Same mel/onset/DP and mean normalized deficit as the pinned legacy source.
    spectrogram = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP, n_mels=64)
    db = librosa.power_to_db(spectrogram, ref=np.max)
    onset = librosa.onset.onset_strength(S=db, sr=SR, hop_length=HOP)
    replacements = {
        "__beat_track_dp": legacy._stable_dp, "__last_beat": legacy._last_beat,
        "__dp_backtrack": legacy._backtrack, "__trim_beats": legacy._trim_beats,
    }
    with legacy._BEAT_PATCH_LOCK:
        original = {name: getattr(librosa.beat, name) for name in replacements}
        try:
            for name, function in replacements.items():
                setattr(librosa.beat, name, function)
            tempo, beats = librosa.beat.beat_track(
                onset_envelope=onset, sr=SR, hop_length=HOP, trim=True,
            )
        finally:
            for name, function in original.items():
                setattr(librosa.beat, name, function)
    result = grid_quality(beats)
    result.update(detected_bpm=float(np.asarray(tempo).item()), onbeat_support_deficit=None)
    gaps = np.diff(beats)
    if len(gaps) < 4:
        result["reason"] = "fewer_than_5_detected_beats"
        return result
    support = []
    for i, interval in zip(beats[:-1], gaps):
        center = round(i)
        halfwidth = max(1, round(.08 * interval))
        support.append(float(np.max(onset[max(0, center - halfwidth):min(len(onset), center + halfwidth + 1)])))
    scale = float(np.quantile(onset[beats[0]:beats[-1] + 1], .95))
    if not math.isfinite(scale) or scale <= 1e-8:
        result["reason"] = "insufficient_onset_energy"
        return result
    normalized = np.asarray(support) / scale
    value = float(np.mean(1 - np.clip(normalized, 0, 1)))
    result["onbeat_support_deficit"] = value if math.isfinite(value) else None
    return result


def extract_array(y: np.ndarray, sample_rate: int = SR, *, audio_scope: str = "clip") -> dict:
    if isinstance(sample_rate, bool) or sample_rate != SR:
        raise ValueError("sample_rate_must_be_22050")
    if audio_scope not in {"clip", "full"}:
        raise ValueError("audio_scope_must_be_clip_or_full")
    values = np.asarray(y)
    if values.ndim != 1 or np.iscomplexobj(values):
        raise ValueError("pcm_must_be_real_mono")
    values = np.asarray(values, dtype=np.float32)
    result = _base()
    duration = len(values) / SR
    result.update(source_duration_seconds=duration, audio_scope=audio_scope)
    result["source_pcm_sha256"] = hashlib.sha256(values.astype("<f4", copy=False).tobytes()).hexdigest()
    if not np.isfinite(values).all():
        result["reason"] = "nonfinite_pcm"
        return result
    if audio_scope == "clip" and duration > CLIP_MAX_SOURCE_SECONDS:
        result["reason"] = "clip_source_too_long_use_explicit_full_scope"
        return result
    start = max(0, math.floor(duration / 2) - 15) if audio_scope == "full" else 0
    values = values[int(start * SR):int((start + MAX_SECONDS) * SR)]
    result.update(segment_start_seconds=start, duration_seconds=len(values) / SR)
    result["pcm_sha256"] = hashlib.sha256(values.astype("<f4", copy=False).tobytes()).hexdigest()
    if len(values) < MIN_SECONDS * SR:
        result["reason"] = "short_audio"
        return result
    try:
        result["tempo_bpm"] = legacy._legacy_tempo(values)
    except ValueError as exc:
        if str(exc) not in {"silent_or_nearly_silent", "no_active_spectral_frames"}:
            raise
        result["reason"] = str(exc)
        return result
    librosa = legacy._librosa()
    result["pulse_clarity"] = legacy._legacy_pulse(values, librosa)
    result.update(_grid_and_deficit(values, librosa))
    if result["onbeat_support_deficit"] is None:
        result["reason"] = result["reason"] or "missing_onbeat_support_deficit"
    else:
        result["status"] = "ok"
        missing = [name for name in FEATURE_COLUMNS if result[name] is None]
        if missing:
            result["reason"] = "|".join("missing_" + name for name in missing)
    return result


def extract_file(path: Path, track_id: str, *, audio_scope: str = "clip") -> dict:
    result = _base()
    result.update(track_id=track_id, audio_scope=audio_scope)
    try:
        samples, _ = legacy.decode_audio(path)
        result.update(extract_array(samples, audio_scope=audio_scope))
    except legacy.AudioDecodeError as exc:
        result.update(status="error", reason=exc.reason, _error_detail=exc.detail)
    except Exception as exc:
        result.update(status="error", reason="extraction_failed", _error_detail=f"{type(exc).__name__}: {exc}")
    result["track_id"] = track_id
    return result


def eligible(row: dict) -> bool:
    if row.get("status") != "ok" or row.get("grid_status") != "ok":
        return False
    try:
        return all(row.get(name) not in (None, "") and math.isfinite(float(row[name])) for name in FEATURE_COLUMNS)
    except (TypeError, ValueError):
        return False
