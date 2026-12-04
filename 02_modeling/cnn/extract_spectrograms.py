#!/usr/bin/env python3
"""Create local CNN tensors from the reviewed, eligible audio manifest.

Complete extraction writes index.csv. Any per-track failure instead writes
index.partial.csv and exits 2, so default training cannot silently use a subset.
An expected source/PCM hash mismatch aborts the run without a training index.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

from spectrograms import (AudioQualityError, SourceHashError, SOURCE_KINDS,
                          compute_log_mel, decode_audio, plot_log_mel,
                          preprocessing_hash, sha256_file, validate_spec)


REQUIRED_COLUMNS = {
    "track_id", "artist_id", "split", "beginner_binary", "decision_status", "audio_path", "source_kind",
    "expected_source_sha256", "expected_pcm_sha256", "rule_version", "label_version", "reference_sha256", "feature_protocol",
}
NEW_COLUMNS = ["spectrogram_path", "spectrogram_sha256", "preprocessing_sha256", "source_sha256", "pcm_sha256",
               "source_duration_seconds", "offset_seconds", "decoded_samples", "decoded_seconds", "padded_samples",
               "mean_power", "peak_absolute", "decoded_sample_rate", "decoded_channels", "pcm_hash_scope"]
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def normalize_id(value):
    value = str(value).strip()
    if not value:
        raise ValueError("Empty track_id")
    return str(int(value)) if value.isdecimal() else value


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("Missing or duplicate manifest headers")
        missing = REQUIRED_COLUMNS - set(fields)
        if missing:
            raise ValueError("Missing manifest columns: " + ", ".join(sorted(missing)))
        if set(fields) & set(NEW_COLUMNS):
            raise ValueError("Manifest has reserved extraction output columns")
        rows, seen, artists = [], set(), {}
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed manifest row {line}")
            track_id = normalize_id(row["track_id"])
            if track_id in seen:
                raise ValueError(f"Duplicate normalized track_id: {track_id}")
            seen.add(track_id)
            row["track_id"] = track_id
            if row["source_kind"] not in SOURCE_KINDS:
                raise ValueError(f"{track_id}: source_kind must be fma_clip or full_track")
            if not row["audio_path"].strip():
                raise ValueError(f"{track_id}: missing audio_path")
            split = row["split"]
            if split not in {"train", "validation", "test", "external"}:
                raise ValueError(f"{track_id}: invalid fixed split")
            if split == "external":
                if row["decision_status"] != "external":
                    raise ValueError(f"{track_id}: external rows need decision_status=external")
            else:
                if row["decision_status"] != "labeled" or row["beginner_binary"] not in {"0", "1"}:
                    raise ValueError(f"{track_id}: only explicitly labeled 0/1 rows may enter training")
                if row["feature_protocol"] != "clip30_three_features_v1":
                    raise ValueError(f"{track_id}: expected 30-second label provenance")
                for field in ("rule_version", "label_version", "reference_sha256"):
                    if not row[field].strip():
                        raise ValueError(f"{track_id}: missing {field}")
                if not HASH_RE.fullmatch(row["reference_sha256"]):
                    raise ValueError(f"{track_id}: invalid reference_sha256")
                artist_id = normalize_id(row["artist_id"])
                row["artist_id"] = artist_id
                if artists.setdefault(artist_id, split) != split:
                    raise ValueError(f"Artist crosses fixed splits: {artist_id}")
            for field in ("expected_source_sha256", "expected_pcm_sha256"):
                value = row[field].strip().lower()
                if value and not HASH_RE.fullmatch(value):
                    raise ValueError(f"{track_id}: invalid {field}")
                row[field] = value
            rows.append(row)
    if not rows:
        raise ValueError("No eligible input rows in manifest")
    return fields, rows


def write_csv(path, fields, rows):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tool_version(name):
    command = shutil.which(name)
    if command is None:
        return None
    try:
        result = subprocess.run([command, "-version"], capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.splitlines()[0]
    except (subprocess.SubprocessError, OSError, IndexError):
        return "version_unavailable"


def extract_manifest(manifest_path, config_path, output_dir, preview_limit=3):
    import librosa

    manifest_path = Path(manifest_path).resolve(strict=True)
    config_path = Path(config_path).resolve(strict=True)
    output_dir = Path(output_dir).absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError("output-dir must be a new, non-existing directory")
    if type(preview_limit) is not int or preview_limit < 0:
        raise ValueError("preview-limit must be a nonnegative integer")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    spec = validate_spec(config)
    preprocessing_sha = preprocessing_hash(config)
    fields, rows = read_manifest(manifest_path)
    if shutil.which("ffmpeg") is None or (any(row["source_kind"] == "full_track" for row in rows) and shutil.which("ffprobe") is None):
        raise RuntimeError("FFmpeg and, for full tracks, ffprobe must be installed")
    # librosa imports lazily. Resolve required functions before creating outputs,
    # so an incomplete environment cannot leave an apparently usable run folder.
    _ = librosa.stft, librosa.filters.mel, librosa.power_to_db
    if preview_limit:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot  # noqa: F401 - dependency preflight
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "spectrograms").mkdir()
    if preview_limit:
        (output_dir / "previews").mkdir()
    index, exclusions, preview_errors = [], [], []
    previews_written = 0
    fatal_error = None
    for row in rows:
        track_id = row["track_id"]
        source = Path(row["audio_path"])
        if not source.is_absolute():
            source = manifest_path.parent / source
        try:
            if row["expected_source_sha256"] and sha256_file(source) != row["expected_source_sha256"]:
                raise SourceHashError("Source SHA-256 differs from the reviewed manifest")
            values, metadata = decode_audio(source, row["source_kind"], config)
            if row["expected_source_sha256"] and metadata["source_sha256"] != row["expected_source_sha256"]:
                raise SourceHashError("Source SHA-256 differs from the reviewed manifest")
            if row["expected_pcm_sha256"] and metadata["pcm_sha256"] != row["expected_pcm_sha256"]:
                raise SourceHashError("Unpadded decoded segment PCM SHA-256 differs from the reviewed manifest")
            tensor = compute_log_mel(values, config)
            basename = hashlib.sha256(track_id.encode("utf-8")).hexdigest() + ".npy"
            relative = Path("spectrograms") / basename
            target = output_dir / relative
            with target.open("xb") as handle:
                np.save(handle, tensor, allow_pickle=False)
            output_row = dict(row)
            output_row.update(metadata)
            output_row.update({"spectrogram_path": relative.as_posix(), "spectrogram_sha256": sha256_file(target),
                               "preprocessing_sha256": preprocessing_sha})
            index.append(output_row)
            if previews_written < preview_limit:
                try:
                    preview_path = output_dir / "previews" / (Path(basename).stem + ".png")
                    plot_log_mel(tensor, config, preview_path)
                    previews_written += 1
                except (OSError, ValueError, ImportError, RuntimeError) as exc:
                    preview_errors.append({"track_id": track_id, "reason": str(exc)})
        except SourceHashError as exc:
            fatal_error = str(exc)
            exclusions.append({"track_id": track_id, "reason": str(exc), "stage": "provenance_fatal"})
            break
        except (AudioQualityError, OSError, ValueError, RuntimeError) as exc:
            exclusions.append({"track_id": track_id, "reason": str(exc), "stage": "decode_or_extract"})
    complete = not exclusions and len(index) == len(rows)
    index_name = None if fatal_error else ("index.csv" if complete else "index.partial.csv")
    if index_name:
        write_csv(output_dir / index_name, fields + NEW_COLUMNS, index)
    write_csv(output_dir / "exclusions.csv", ["track_id", "reason", "stage"], exclusions)
    summary = {
        "schema_version": "cnn_log_mel_extraction_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "fatal_provenance_error" if fatal_error else ("complete" if complete else "incomplete"),
        "manifest_n": len(rows), "extracted_n": len(index), "excluded_n": len(exclusions),
        "unprocessed_n": len(rows) - len(index) - len(exclusions),
        "index_file": index_name, "ready_for_training": complete,
        "preview_n": previews_written, "preview_errors": preview_errors,
        "split_counts": dict(sorted(Counter(row["split"] for row in index).items())),
        "manifest_sha256": sha256_file(manifest_path), "config_file_sha256": sha256_file(config_path),
        "preprocessing_sha256": preprocessing_sha, "spectrogram": spec,
        "tensor_shape": [spec["n_mels"], 1 + (round(spec["sample_rate"] * spec["seconds"]) - spec["n_fft"]) // spec["hop_length"]],
        "code_sha256": {Path(__file__).name: sha256_file(Path(__file__)), "spectrograms.py": sha256_file(Path(__file__).with_name("spectrograms.py"))},
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "librosa": librosa.__version__,
                        "ffmpeg": tool_version("ffmpeg"), "ffprobe": tool_version("ffprobe")},
        "notes": ["No model was trained by extraction.", "Unpadded PCM hash is distinct from zero-padded model input.",
                  "Full-audio S label provenance is retained; CNN input is the declared 30-second segment.",
                  "Partial extraction deliberately does not create index.csv.",
                  "Source audio, tensors, previews and track-level logs are local until publication rights are reviewed."],
    }
    with (output_dir / "extraction_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preview-limit", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        summary = extract_manifest(args.manifest, args.config, args.output_dir, args.preview_limit)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Extraction stopped: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: summary[key] for key in ("status", "manifest_n", "extracted_n", "excluded_n", "unprocessed_n", "index_file", "ready_for_training")}, ensure_ascii=False))
    return 0 if summary["ready_for_training"] and not summary["preview_errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
