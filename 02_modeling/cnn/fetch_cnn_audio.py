"""Fetch only labeled FMA Medium clips into a new private run directory.

The repository's original range/ZIP reader supplies member decoding and CRC
verification. This wrapper adds bounded requests, per-run fresh cache, an exact
ID manifest, file hashes and explicit partial-failure reporting. It never
creates S labels or changes the original acquisition script.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

from prepare_manifest import ManifestError, optional_hash, read_table, write_csv

ARCHIVE_URL = "https://os.unil.cloud.switch.ch/fma/fma_medium.zip"
MAX_FILE_BYTES = 5 * 1024 * 1024
REQUEST_SECONDS = 25
REQUEST_ATTEMPTS = 2
MANIFEST_FIELDS = ["track_id", "audio_path", "source_kind", "source_sha256",
                   "pcm_sha256", "pcm_sha256_origin", "source_url", "archive_member", "license"]
FAILURE_FIELDS = ["track_id", "reason", "detail"]


def load_acquirer():
    source = Path(__file__).resolve().parents[2] / "data/original/data/pipeline/acquire.py"
    if not source.is_file():
        raise ManifestError(f"Original repository acquisition module is missing: {source}")
    spec = importlib.util.spec_from_file_location("_cnn_original_fma_acquisition", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def bounded_request(log_path, records, lock):
    """Build the original reader's request(url, range, attempts) interface."""
    def request(url, spec, attempts=REQUEST_ATTEMPTS):
        if url != ARCHIVE_URL:
            raise ValueError("Only the official FMA Medium archive URL is allowed")
        if not re.fullmatch(r"(?:[0-9]+-[0-9]+|-[0-9]+)", spec):
            raise ValueError("Invalid byte range")
        if spec.startswith("-"):
            expected_length = int(spec[1:])
        else:
            start, end = map(int, spec.split("-"))
            expected_length = end - start + 1
        if expected_length <= 0 or expected_length > MAX_FILE_BYTES + 8192:
            raise ValueError("Requested byte range exceeds the bounded request size")
        last = "request did not run"
        # The wrapper's fixed policy is authoritative even if the old reader
        # supplies its former attempts=3 default.
        for attempt in range(1, REQUEST_ATTEMPTS + 1):
            started = time.monotonic()
            record = {"started_utc": datetime.now(timezone.utc).isoformat(),
                      "url": url, "range": spec, "attempt": attempt}
            try:
                with tempfile.TemporaryDirectory(prefix="cnn_fma_headers_") as temporary:
                    header_path = Path(temporary) / "headers.txt"
                    result = subprocess.run([
                        "curl", "--fail", "--silent", "--show-error",
                        "--connect-timeout", "10", "--max-time", str(REQUEST_SECONDS),
                        "--max-filesize", str(MAX_FILE_BYTES + 8192),
                        "--dump-header", str(header_path), "--range", spec, url,
                    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=REQUEST_SECONDS + 5, check=False)
                    if result.returncode:
                        raise OSError(result.stderr.decode(errors="replace").strip()[:1000])
                    headers = header_path.read_bytes()
                statuses = re.findall(rb"(?im)^HTTP/\S+\s+(\d+)", headers)
                ranges = re.findall(rb"(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)", headers)
                if not statuses or statuses[-1] != b"206" or not ranges:
                    raise OSError("Expected HTTP 206 with an exact Content-Range")
                first, last_byte, total = map(int, ranges[-1])
                expected = ((max(0, total - int(spec[1:])), total - 1)
                            if spec.startswith("-") else tuple(map(int, spec.split("-"))))
                if (first, last_byte) != expected or len(result.stdout) != last_byte - first + 1:
                    raise OSError("Returned byte range or response length does not match the request")
                record.update(status="ok", http_status=206, bytes=len(result.stdout), archive_size=total)
                return first, total, result.stdout
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                last = str(exc)
                record.update(status="error", error=last)
            finally:
                record["elapsed_seconds"] = time.monotonic() - started
                with lock:
                    records.append(record)
                    with Path(log_path).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        raise OSError(f"Range {spec} failed after {REQUEST_ATTEMPTS} attempts: {last}")
    return request


def acquire_audio(labels, metadata, output_dir, workers=4, acquirer=None):
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 8:
        raise ManifestError("--workers must be an integer from 1 to 8")
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ManifestError("--output-dir already exists; use a new private run directory")
    label_rows, label_info = read_table(labels, ("track_id", "decision_status", "beginner_binary"), "labels")
    metadata_rows, metadata_info = read_table(metadata, ("track_id", "archive_member", "license"), "metadata")
    meta = {row["track_id"]: row for row in metadata_rows}
    requested = []
    for row in label_rows:
        if row["decision_status"] not in {"labeled", "hold", "not_selected"}:
            raise ManifestError("Labels have an unsupported decision_status")
        if row["decision_status"] == "labeled":
            if row["beginner_binary"] not in {"0", "1"}:
                raise ManifestError("Labeled rows must contain beginner_binary exactly 0 or 1")
            track_id = row["track_id"]
            if track_id not in meta:
                raise ManifestError(f"Labeled track {track_id} is missing from metadata")
            number = f"{int(track_id):06d}"
            expected = f"fma_medium/{number[:3]}/{number}.mp3"
            if meta[track_id]["archive_member"] != expected:
                raise ManifestError(f"Track {track_id} metadata is not the expected FMA Medium member")
            meta[track_id]["pcm_sha256"] = optional_hash(meta[track_id].get("pcm_sha256", ""), "metadata.pcm_sha256")
            requested.append(track_id)
        elif row["beginner_binary"]:
            raise ManifestError("hold/not_selected rows must have a blank binary label")
    if not requested:
        raise ManifestError("No labeled tracks were requested; nothing will be downloaded")
    if acquirer is None:
        if shutil.which("curl") is None:
            raise ManifestError("curl is required for bounded range requests")
        acquirer, module_info = load_acquirer()
    else:
        module_info = {"kind": "injected_for_software_test"}
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "audio").mkdir()
    cache_dir = output_dir / "archive_cache"
    cache_dir.mkdir()
    # A newly created directory prevents archive() from using its stale-size
    # cache fast path. Its size comes from the actual Content-Range response.
    acquirer.ROOT = cache_dir
    requests, lock = [], threading.Lock()
    acquirer.request = bounded_request(output_dir / "requests.jsonl", requests, lock)
    started = time.monotonic()
    rows, failures = [], []
    archive = None
    try:
        archive = acquirer.archive("fma_medium.zip", "medium_tail")
        entries = {}
        for info in archive.infolist():
            if info.filename in entries:
                raise ValueError("Archive contains duplicate member names")
            entries[info.filename] = info

        def fetch(track_id):
            member = meta[track_id]["archive_member"]
            info = entries.get(member)
            if info is None:
                return None, {"track_id": track_id, "reason": "missing_archive_member", "detail": member}
            if not 0 < info.file_size <= MAX_FILE_BYTES or not 0 < info.compress_size <= MAX_FILE_BYTES:
                return None, {"track_id": track_id, "reason": "member_size_out_of_bounds",
                              "detail": f"compressed={info.compress_size}, decoded={info.file_size}; limit={MAX_FILE_BYTES}"}
            try:
                data = acquirer.entry_bytes(archive, info)
                # ZipFile.open/read verifies CRC through the original reader.
                if len(data) != info.file_size:
                    raise ValueError("Decoded member size differs from the ZIP directory")
                relative = f"audio/{int(track_id):06d}.mp3"
                with (output_dir / relative).open("xb") as stream:
                    stream.write(data)
                return {"track_id": track_id, "audio_path": relative, "source_kind": "fma_clip",
                        "source_sha256": hashlib.sha256(data).hexdigest(),
                        "pcm_sha256": meta[track_id]["pcm_sha256"],
                        "pcm_sha256_origin": "eda_metadata_expected_not_decoded_here" if meta[track_id]["pcm_sha256"] else "unknown",
                        "source_url": ARCHIVE_URL, "archive_member": member,
                        "license": meta[track_id]["license"]}, None
            except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile) as exc:
                return None, {"track_id": track_id, "reason": "member_acquisition_failed", "detail": str(exc)[:2000]}

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(fetch, track_id) for track_id in requested]
            for future in as_completed(futures):
                row, failure = future.result()
                if row is not None:
                    rows.append(row)
                else:
                    failures.append(failure)
                done = len(rows) + len(failures)
                if done % 50 == 0 or done == len(requested):
                    print(f"Acquired {len(rows)}/{len(requested)} clips; processed {done}; failures {len(failures)}", flush=True)
    except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile) as exc:
        processed = {row["track_id"] for row in rows} | {row["track_id"] for row in failures}
        failures.extend({"track_id": track_id, "reason": "archive_acquisition_failed", "detail": str(exc)[:2000]}
                        for track_id in requested if track_id not in processed)
    finally:
        if archive is not None:
            archive.close()
    rows.sort(key=lambda row: int(row["track_id"]))
    failures.sort(key=lambda row: int(row["track_id"]))
    complete = not failures and len(rows) == len(requested)
    manifest_name = "audio_manifest.csv" if complete else "audio_manifest.partial.csv"
    write_csv(output_dir / manifest_name, MANIFEST_FIELDS, rows)
    write_csv(output_dir / "failures.csv", FAILURE_FIELDS, failures)
    audit = {"schema_version": "cnn_medium_acquisition_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
             "status": "complete" if complete else "incomplete", "source_url": ARCHIVE_URL,
             "inputs": {"labels": label_info, "metadata": metadata_info}, "original_acquirer": module_info,
             "requested_labeled_tracks": len(requested), "acquired_tracks": len(rows), "failed_tracks": len(failures),
             "skipped_nonlabeled_tracks": len(label_rows) - len(requested), "workers": workers,
             "max_file_bytes": MAX_FILE_BYTES, "request_timeout_seconds": REQUEST_SECONDS,
             "attempts_per_request": REQUEST_ATTEMPTS, "network_requests": len(requests),
             "successful_requests": sum(r["status"] == "ok" for r in requests),
             "downloaded_range_bytes": sum(r.get("bytes", 0) for r in requests),
             "elapsed_seconds": time.monotonic() - started,
             "failure_reasons": dict(Counter(row["reason"] for row in failures)),
             "output_manifest": manifest_name, "manifest_sha256": hashlib.sha256((output_dir / manifest_name).read_bytes()).hexdigest(),
             "source_files_sha256_computed_for_acquired_tracks": True, "zip_crc_verified_for_acquired_tracks": True,
             "pcm_decoded_or_verified_here": False, "pcm_hash_policy": "Expectations copied from EDA metadata; extract_spectrograms must verify decoded PCM",
             "labels_created_or_changed": False, "models_trained": False,
             "notes": ["Keep audio, cache, manifests and per-track logs in local_only; this command does not publish them.",
                       "A complete acquisition manifest is emitted only when every intended labeled ID succeeds.",
                       "Partial acquisition is not a complete CNN experiment."]}
    with (output_dir / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        result = acquire_audio(args.labels, args.metadata, args.output_dir, args.workers)
    except (ManifestError, OSError, ImportError) as exc:
        print("STOPPED: " + str(exc), file=sys.stderr)
        return 2
    print(f"{result['status']}: {result['acquired_tracks']}/{result['requested_labeled_tracks']} clips. See audit.json.")
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
