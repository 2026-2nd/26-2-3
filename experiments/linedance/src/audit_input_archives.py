"""Audit local audio archives; never reconstruct Sprint IDs, features, or folds."""
import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile, ZipFile

EXPECTED = {"beginner": 15, "advanced": 15, "line_other": 15,
            "ballad": 16, "idol_dance": 16, "hiphop": 16}
AUDIO = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
RATE = 22050


def inspect_audio(data, ffmpeg):
    # Canonical PCM for exact duplicate detection, not the original feature extractor.
    run = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-err_detect", "explode",
         "-i", "pipe:0", "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
         "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"],
        input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    pcm = run.stdout
    if run.returncode or run.stderr or not pcm or len(pcm) % 2:
        raise ValueError("invalid audio stream")
    return hashlib.sha256(data).hexdigest(), hashlib.sha256(pcm).hexdigest(), len(pcm) / (2 * RATE)


def duplicate_excess(hashes):
    return sum(n - 1 for n in Counter(hashes).values() if n > 1)


def audit(archives, ffmpeg, workers=2):
    groups, encoded, decoded = {}, [], []
    for group, expected in EXPECTED.items():
        stats = {"expected": expected, "audio_entries": 0, "read_errors": 0,
                 "decode_errors": 0, "decoded": 0, "under_30s": 0}
        durations = []
        try:
            with ZipFile(archives[group]) as archive, ThreadPoolExecutor(max_workers=workers) as pool:
                entries = [e for e in archive.infolist() if not e.is_dir()
                           and Path(e.filename).suffix.lower() in AUDIO]
                stats["audio_entries"] = len(entries)
                pending = []
                for entry in entries:
                    try:
                        data = archive.read(entry)  # member CRC checked by zipfile
                    except (BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError):
                        stats["read_errors"] += 1
                        continue
                    pending.append(pool.submit(inspect_audio, data, ffmpeg))
                for task in pending:
                    try:
                        raw, pcm, duration = task.result()
                    except (ValueError, OSError, subprocess.SubprocessError):
                        stats["decode_errors"] += 1
                        continue
                    encoded.append(raw)
                    decoded.append(pcm)
                    durations.append(duration)
        except (BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError):
            stats["read_errors"] += 1
        stats["decoded"] = len(durations)
        stats["under_30s"] = sum(x < 30 for x in durations)
        stats["min_duration_s"] = round(min(durations), 3) if durations else None
        stats["max_duration_s"] = round(max(durations), 3) if durations else None
        groups[group] = stats
    result = {"groups": groups, "expected_total": sum(EXPECTED.values()),
              "decoded_total": len(decoded), "encoded_duplicate_excess": duplicate_excess(encoded),
              "canonical_pcm_duplicate_excess": duplicate_excess(decoded)}
    result["passed"] = (all(s["audio_entries"] == s["decoded"] == s["expected"]
                            and not s["read_errors"] and not s["decode_errors"]
                            and not s["under_30s"] for s in groups.values())
                        and not result["encoded_duplicate_excess"]
                        and not result["canonical_pcm_duplicate_excess"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for group in EXPECTED:
        parser.add_argument("--" + group.replace("_", "-"), required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or args.workers < 1:
        parser.error("FFmpeg on PATH and a positive worker count are required")
    result = audit({group: getattr(args, group) for group in EXPECTED}, ffmpeg, args.workers)
    # No track names, hashes, paths or audio are emitted.
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
