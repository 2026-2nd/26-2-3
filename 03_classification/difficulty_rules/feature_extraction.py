"""Three legacy full-audio inputs for the frozen numerical S rule.

This module extracts features only. It neither loads nor fits a classifier and
does not select songs, assign difficulty labels, or download audio. The tempo,
pulse and beat-grid definitions deliberately differ from the current 30-second
15-feature modeling pipeline. See the accompanying provenance documentation.
"""
from __future__ import annotations

import hashlib
import math
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, signal


SR = 22050
HOP = 512
N_FFT = 2048
MIN_SECONDS = 25
FEATURE_PROTOCOL = "legacy_full_audio"
EXTRACTOR_VERSION = "legacy_full_audio_three_features_v1"
REQUIRED_LIBROSA_VERSION = "0.11.0"
FEATURE_COLUMNS = ("tempo_bpm", "pulse_clarity", "onbeat_support_deficit")
OUTPUT_COLUMNS = (
    "track_id", *FEATURE_COLUMNS, "status", "grid_status", "grid_reason",
    "reason", "detected_bpm", "n_beats", "duration_seconds", "pcm_sha256",
    "feature_protocol", "extractor_version",
)

_BEAT_PATCH_LOCK = threading.RLock()
_F = np.fft.rfftfreq(N_FFT, 1 / SR)
_WINDOW = signal.windows.hann(N_FFT, sym=False).astype("float32")
_MEL_F = 2595 * np.log10(1 + _F / 700)
_BINS = np.linspace(0, _MEL_F[-1], 66)
_MEL = np.maximum(
    0,
    np.minimum(
        (_MEL_F[None, :] - _BINS[:-2, None]) / (_BINS[1:-1, None] - _BINS[:-2, None]),
        (_BINS[2:, None] - _MEL_F[None, :]) / (_BINS[2:, None] - _BINS[1:-1, None]),
    ),
).astype("float32")


class AudioDecodeError(RuntimeError):
    """A decoding failure with a generic CSV code and private diagnostic detail."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def _librosa():
    import librosa

    if librosa.__version__ != REQUIRED_LIBROSA_VERSION:
        raise RuntimeError(
            "This legacy extractor requires librosa==0.11.0; "
            f"found {librosa.__version__}."
        )
    return librosa


def _base_result() -> dict[str, Any]:
    return {
        "track_id": "", **{name: None for name in FEATURE_COLUMNS},
        "status": "hold", "grid_status": "not_evaluated", "grid_reason": "",
        "reason": "", "detected_bpm": None, "n_beats": None,
        "duration_seconds": None, "pcm_sha256": "",
        "feature_protocol": FEATURE_PROTOCOL, "extractor_version": EXTRACTOR_VERSION,
    }


def decode_audio(path: Path) -> tuple[np.ndarray, str]:
    """Decode the first audio stream in full; no trimming or loudness adjustment.

    FFmpeg is called without a shell. ``-nostdin`` and ``-xerror`` match the
    original decoder. Compressed-file hashes are recorded by the manifest CLI;
    the returned hash here identifies the decoded little-endian float32 PCM.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise AudioDecodeError("audio_not_found", str(path))
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
        "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR),
        "-f", "f32le", "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=120, check=True,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg_not_found", str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("decode_timeout", str(exc)) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode(errors="replace")
        raise AudioDecodeError("decode_failed", detail) from exc
    except OSError as exc:
        raise AudioDecodeError("audio_io_error", str(exc)) from exc
    pcm = completed.stdout
    if len(pcm) % np.dtype("<f4").itemsize:
        raise AudioDecodeError("invalid_pcm_byte_count")
    return np.frombuffer(pcm, dtype="<f4"), hashlib.sha256(pcm).hexdigest()


def _legacy_tempo(y: np.ndarray) -> float | None:
    """Preserve previous_extract.py's tempo, including its unbounded output.

    Other baseline features and the later onset-chain DP are omitted because
    neither affects this tempo. The original onset, FFT precision, prior,
    local-maximum choice and parabolic interpolation are retained.
    """
    frames = sliding_window_view(y, N_FFT)[::HOP]
    rawpow = np.mean(frames**2, axis=1)
    if float(np.mean(rawpow)) < 1e-9:
        raise ValueError("silent_or_nearly_silent")
    power = (np.abs(fft.rfft(frames * _WINDOW, axis=1)) ** 2).astype("float32")
    if not np.any(power.sum(axis=1) > 1e-12):
        raise ValueError("no_active_spectral_frames")
    mel = power @ _MEL.T
    db = 10 * np.log10(np.maximum(mel, 1e-12))
    onset = np.r_[0., np.maximum(np.diff(db, axis=0), 0).mean(axis=1)]
    rate = SR / HOP
    peaks, _ = signal.find_peaks(
        onset, distance=round(.12 * rate),
        prominence=max(float(np.std(onset)) * .5, 1e-7),
    )
    if len(peaks) < 4:
        return None
    centered = onset - onset.mean()
    ac = signal.correlate(centered, centered, method="fft")[len(centered) - 1:]
    lo, hi = int(np.ceil(60 * rate / 200)), int(np.floor(60 * rate / 55))
    local, _ = signal.find_peaks(ac)
    candidates = local[(local >= lo) & (local <= hi)]
    if not len(candidates) or ac[0] <= 0:
        return None
    prior = np.exp(-.5 * (np.log2((60 * rate / candidates) / 120) / 1.0) ** 2)
    lag = int(candidates[np.argmax(ac[candidates] * prior)])
    if ac[lag] / ac[0] < .08:
        return None
    offset = float(np.clip(
        .5 * (ac[lag - 1] - ac[lag + 1])
        / (ac[lag - 1] - 2 * ac[lag] + ac[lag + 1]), -.5, .5,
    ))
    value = 60 * rate / (lag + offset)
    return float(value) if math.isfinite(value) else None


def _legacy_pulse(y: np.ndarray, librosa) -> float | None:
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    onset = onset - onset.mean(dtype=np.float64)
    lo = int(np.ceil(.25 * SR / HOP))
    hi = int(np.floor(2 * SR / HOP))
    ac = librosa.autocorrelate(onset, max_size=hi + 1)
    if len(ac) <= hi or ac[0] <= 1e-12:
        return None
    value = float(np.clip(np.max(ac[lo:hi + 1]) / ac[0], -1, 1))
    return value if math.isfinite(value) else None


def _stable_dp(local, fpb, tightness):
    """Original eight_v2 recurrence; intentionally preserves its tie behavior."""
    back = np.full(len(local), -1, dtype=np.int32)
    cumulative = np.empty_like(local)
    first = True
    threshold = .01 * local.max()
    for i, value in enumerate(local):
        period = float(fpb[0] if len(fpb) == 1 else fpb[i])
        lo = max(0, i - int(2 * period))
        hi = i - int(round(period / 2))
        if hi >= lo:
            locations = np.arange(hi, lo - 1, -1)
            scores = cumulative[locations] - tightness * (
                np.log(i - locations) - np.log(period)
            ) ** 2
            j = np.argmax(scores)
            cumulative[i] = value + scores[j]
            parent = locations[j]
        else:
            cumulative[i] = value
            parent = -1
        if not (first and value < threshold):
            back[i] = parent
            first = False
    return back, cumulative


def _last_beat(cumulative):
    # Imported only during the version-checked, locked beat call.
    librosa = _librosa()
    mask = librosa.util.localmax(cumulative)
    if not np.any(mask):
        return len(cumulative) - 1
    candidates = np.flatnonzero(mask & (cumulative >= .5 * np.median(cumulative[mask])))
    return int(candidates[-1]) if len(candidates) else len(cumulative) - 1


def _backtrack(links, index, beats):
    while index >= 0:
        beats[index] = True
        index = links[index]


def _trim_beats(local_score, beats, trim):
    if not beats.any():
        return beats
    # This slice deliberately matches the archived implementation, including
    # its use of len(local_score), rather than introducing a new trim policy.
    smooth = np.convolve(local_score[beats], np.hanning(5))[2:len(local_score) + 2]
    threshold = .5 * np.sqrt(np.mean(smooth**2)) if trim else 0
    active = np.flatnonzero(local_score > threshold)
    result = beats.copy()
    if len(active):
        result[:active[0]] = False
        result[active[-1] + 1:] = False
    else:
        result[:] = False
    return result


def _legacy_grid_and_deficit(y: np.ndarray, librosa) -> dict[str, Any]:
    spectrogram = librosa.feature.melspectrogram(
        y=y, sr=SR, hop_length=HOP, n_mels=64,
    )
    db = librosa.power_to_db(spectrogram, ref=np.max)
    onset = librosa.onset.onset_strength(S=db, sr=SR, hop_length=HOP)
    replacements = {
        "__beat_track_dp": _stable_dp, "__last_beat": _last_beat,
        "__dp_backtrack": _backtrack, "__trim_beats": _trim_beats,
    }
    with _BEAT_PATCH_LOCK:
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
    grid_status, grid_reason = "ok", ""
    gaps = np.diff(beats)
    if len(beats) < 97:
        grid_status, grid_reason = "hold", "fewer_than_97_beat_marks"
    else:
        median = np.median(gaps)
        regular = float(np.mean(abs(gaps - median) <= max(2, median * .20)))
        half = float(np.mean((gaps < median * .65) | (gaps > median * 1.55)))
        if regular < .85 or half > .04:
            grid_status, grid_reason = "hold", "irregular_detected_grid"
    result = {
        "grid_status": grid_status, "grid_reason": grid_reason,
        "detected_bpm": float(np.asarray(tempo).item()), "n_beats": int(len(beats)),
        "onbeat_support_deficit": None,
    }
    if len(gaps) < 4:
        result["reason"] = "fewer_than_5_detected_beats"
        return result
    support = []
    for i, interval in zip(beats[:-1], gaps):
        center = round(i)
        halfwidth = max(1, round(.08 * interval))
        support.append(float(np.max(
            onset[max(0, center - halfwidth):min(len(onset), center + halfwidth + 1)]
        )))
    scale = float(np.quantile(onset[beats[0]:beats[-1] + 1], .95))
    if not math.isfinite(scale) or scale <= 1e-8:
        result["reason"] = "insufficient_onset_energy"
        return result
    normalized = np.asarray(support) / scale
    value = float(np.mean(1 - np.clip(normalized, 0, 1)))
    result["onbeat_support_deficit"] = value if math.isfinite(value) else None
    return result


def extract_array(y: np.ndarray, sample_rate: int = SR) -> dict[str, Any]:
    """Extract from a full mono PCM array, with explicit unavailable-value states.

    Wrong sample rate, complex samples or multichannel arrays violate the API
    and raise ValueError. Short, nonfinite or nearly silent audio returns a hold.
    A successfully calculated but unreliable beat grid remains status='ok' with
    grid_status='hold', matching the original two-status contract. A finite
    tempo is not invented when the original estimator finds insufficient evidence.
    """
    if isinstance(sample_rate, bool) or sample_rate != SR:
        raise ValueError("sample_rate must be 22050; decode_audio performs resampling")
    values = np.asarray(y)
    if values.ndim != 1 or np.iscomplexobj(values):
        raise ValueError("y must be a real, one-dimensional mono PCM array")
    values = np.asarray(values, dtype=np.float32)
    result = _base_result()
    result["duration_seconds"] = len(values) / SR
    result["pcm_sha256"] = hashlib.sha256(
        values.astype("<f4", copy=False).tobytes(order="C")
    ).hexdigest()
    if not np.isfinite(values).all():
        result["reason"] = "nonfinite_pcm"
        return result
    if len(values) < MIN_SECONDS * SR:
        result["reason"] = "short_audio"
        return result
    try:
        result["tempo_bpm"] = _legacy_tempo(values)
    except ValueError as exc:
        if str(exc) not in {"silent_or_nearly_silent", "no_active_spectral_frames"}:
            raise
        result["reason"] = str(exc)
        return result
    librosa = _librosa()
    result["pulse_clarity"] = _legacy_pulse(values, librosa)
    result.update(_legacy_grid_and_deficit(values, librosa))
    if result["onbeat_support_deficit"] is None:
        result["status"] = "hold"
        if not result["reason"]:
            result["reason"] = "missing_onbeat_support_deficit"
    else:
        result["status"] = "ok"
        missing = [name for name in FEATURE_COLUMNS if result[name] is None]
        if missing:
            result["reason"] = "|".join("missing_" + name for name in missing)
    return result


def extract_file(path: Path, track_id: Any) -> dict[str, Any]:
    """Return one row even when a local audio file cannot be decoded or analyzed.

    ``_error_detail`` is diagnostic metadata for a private audit only; the CLI
    never writes it or a source path to the feature CSV.
    """
    result = _base_result()
    result["track_id"] = track_id
    try:
        samples, digest = decode_audio(path)
        result["pcm_sha256"] = digest
        result["duration_seconds"] = len(samples) / SR
        result.update(extract_array(samples))
        result["pcm_sha256"] = digest
    except AudioDecodeError as exc:
        result.update(status="error", reason=exc.reason, _error_detail=exc.detail)
    except Exception as exc:
        result.update(
            status="error", reason="extraction_failed",
            _error_detail=f"{type(exc).__name__}: {exc}",
        )
    result["track_id"] = track_id
    return result
