"""Fixed waveform decoding and log-mel tensors for the CNN baseline.

The model receives a float32 array, not the annotated PNG. PCM hashes cover
the decoded, unpadded segment. No peak or loudness normalization is applied.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np


DEFAULT_SPECTROGRAM = {
    "sample_rate": 22050, "n_fft": 2048, "hop_length": 512, "n_mels": 128,
    "seconds": 30, "minimum_seconds": 25, "center": False, "window": "hann",
    "power": 2, "fmin": 0, "fmax": 11025, "htk": False, "mel_norm": "slaney",
    "db_ref": 1, "amin": 1e-10, "top_db": 80,
}
SOURCE_KINDS = frozenset({"fma_clip", "full_track"})


class AudioQualityError(ValueError):
    """Decode or quality failure; this track must be recorded as excluded."""


class SourceHashError(ValueError):
    """Provenance mismatch; stop the extraction rather than changing input."""


def validate_spec(config):
    if not isinstance(config, dict):
        raise ValueError("spectrogram config must be an object")
    spec = config.get("spectrogram", config)
    if not isinstance(spec, dict):
        raise ValueError("spectrogram config must be an object")
    missing = set(DEFAULT_SPECTROGRAM) - set(spec)
    if missing:
        raise ValueError("Missing spectrogram settings: " + ", ".join(sorted(missing)))
    for key, expected in DEFAULT_SPECTROGRAM.items():
        actual = spec[key]
        if isinstance(expected, bool):
            valid = actual is expected
        elif isinstance(expected, str):
            valid = actual == expected
        elif isinstance(actual, bool) or not isinstance(actual, (int, float)):
            valid = False
        else:
            valid = math.isfinite(actual) and actual == expected
        if not valid:
            raise ValueError(f"This frozen baseline requires spectrogram.{key}={expected!r}")
    for key in ("sample_rate", "n_fft", "hop_length", "n_mels"):
        if type(spec[key]) is not int:
            raise ValueError(f"spectrogram.{key} must be an integer")
    return spec


def preprocessing_hash(config):
    spec = validate_spec(config)
    encoded = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pcm_sha256(y):
    """Hash the unpadded mono little-endian float32 PCM bytes."""
    return hashlib.sha256(np.ascontiguousarray(y, dtype="<f4").tobytes(order="C")).hexdigest()


def validate_pcm(y, config):
    spec = validate_spec(config)
    values = np.asarray(y)
    if values.ndim != 1 or not values.size:
        raise AudioQualityError("Expected nonempty mono PCM")
    if not np.isfinite(values).all():
        raise AudioQualityError("Non-finite PCM samples")
    minimum = round(spec["sample_rate"] * spec["minimum_seconds"])
    maximum = round(spec["sample_rate"] * spec["seconds"])
    if len(values) < minimum:
        raise AudioQualityError(f"Decoded audio is shorter than {spec['minimum_seconds']} seconds")
    if len(values) > maximum:
        raise AudioQualityError(f"Decoded audio exceeds the fixed {spec['seconds']}-second segment")
    mean_power = float(np.mean(np.square(values.astype(np.float64))))
    if not math.isfinite(mean_power) or mean_power < 1e-9:
        raise AudioQualityError("Decoded audio mean power is below 1e-9")
    return mean_power


def probe_duration(path):
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("ffprobe is required to select the central segment of a full track")
    command = [executable, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)]
    try:
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        duration = float(json.loads(result.stdout.decode("utf-8"))["format"]["duration"])
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, UnicodeError) as exc:
        raise AudioQualityError("ffprobe could not determine a finite source duration") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise AudioQualityError("Invalid source duration")
    return duration


def decode_audio(path, source_kind, config):
    """Return (unpadded <f4 PCM, metadata) using the first audio stream.

    FMA clips start at their existing beginning. Full tracks use
    max(0, floor(duration/2)-15) seconds before decoding at most 30 seconds.
    """
    spec = validate_spec(config)
    if source_kind not in SOURCE_KINDS:
        raise ValueError("source_kind must be fma_clip or full_track")
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise AudioQualityError("Audio path is not a file")
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("FFmpeg is required for waveform decoding")
    source_hash = sha256_file(source)
    duration = probe_duration(source) if source_kind == "full_track" else None
    offset = max(0.0, math.floor(duration / 2) - spec["seconds"] / 2) if duration is not None else 0.0
    command = [executable, "-v", "error", "-nostdin", "-i", str(source), "-map", "0:a:0"]
    if offset:
        command += ["-ss", str(offset)]
    command += ["-t", str(spec["seconds"]), "-ac", "1", "-ar", str(spec["sample_rate"]),
                "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    try:
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    except (subprocess.SubprocessError, OSError) as exc:
        raise AudioQualityError("FFmpeg failed to decode the selected first-audio segment") from exc
    if not result.stdout or len(result.stdout) % 4:
        raise AudioQualityError("Decoder returned empty or incomplete float32 PCM")
    values = np.frombuffer(result.stdout, dtype="<f4").copy()
    mean_power = validate_pcm(values, config)
    if sha256_file(source) != source_hash:
        raise SourceHashError("Source file changed during decoding")
    metadata = {
        "source_sha256": source_hash, "pcm_sha256": pcm_sha256(values),
        "source_kind": source_kind, "source_duration_seconds": duration,
        "offset_seconds": offset, "decoded_samples": len(values),
        "decoded_seconds": len(values) / spec["sample_rate"],
        "padded_samples": round(spec["seconds"] * spec["sample_rate"]) - len(values),
        "mean_power": mean_power, "peak_absolute": float(np.max(np.abs(values))),
        "decoded_sample_rate": spec["sample_rate"], "decoded_channels": 1,
        "pcm_hash_scope": "selected_segment_unpadded_mono_float32le",
    }
    return values, metadata


def compute_log_mel(y, config):
    """Create the fixed (128,1288) model tensor; no per-track normalization."""
    import librosa

    spec = validate_spec(config)
    validate_pcm(y, config)
    samples = round(spec["sample_rate"] * spec["seconds"])
    values = np.ascontiguousarray(y, dtype=np.float32)
    if values.size < samples:
        values = np.pad(values, (0, samples - values.size), mode="constant", constant_values=0)
    transformed = librosa.stft(values, n_fft=spec["n_fft"], hop_length=spec["hop_length"],
                               win_length=spec["n_fft"], window=spec["window"], center=spec["center"])
    power = np.abs(transformed) ** spec["power"]
    filters = librosa.filters.mel(sr=spec["sample_rate"], n_fft=spec["n_fft"], n_mels=spec["n_mels"],
                                  fmin=spec["fmin"], fmax=spec["fmax"], htk=spec["htk"],
                                  norm=spec["mel_norm"], dtype=np.float32)
    mel_power = filters @ power
    db = librosa.power_to_db(mel_power, ref=spec["db_ref"], amin=spec["amin"], top_db=spec["top_db"])
    result = np.ascontiguousarray(db, dtype=np.float32)
    expected = (spec["n_mels"], 1 + (samples - spec["n_fft"]) // spec["hop_length"])
    if result.shape != expected or not np.isfinite(result).all():
        raise AudioQualityError("Unexpected spectrogram shape or non-finite values")
    return result


def plot_log_mel(values, config, output_path, title="Log-mel spectrogram"):
    """Annotated human preview, separate from the unannotated model tensor."""
    import librosa.display
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    spec = validate_spec(config)
    target = Path(output_path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Preview already exists: {target}")
    figure, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    image = librosa.display.specshow(values, sr=spec["sample_rate"], hop_length=spec["hop_length"],
                                    n_fft=spec["n_fft"], x_axis="time", y_axis="mel", htk=spec["htk"],
                                    fmin=spec["fmin"], fmax=spec["fmax"], cmap="magma", ax=axis)
    axis.set(title=title, xlabel="Time (s)", ylabel="Mel frequency (Hz)")
    figure.colorbar(image, ax=axis, label="Power (dB, reference=1)")
    figure.savefig(target, dpi=160)
    plt.close(figure)
