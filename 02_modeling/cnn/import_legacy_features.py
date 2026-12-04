"""Import the exact previously audited full-audio feature table for S labeling.

The recognized source bytes establish legacy_full_audio provenance. This is not
a general switch for assigning that protocol to arbitrary CSV data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

MEMBER = "fma_support/model_data.csv"
MEMBER_SHA256 = "f0d66203b89baa121d7b190d60b726d3358ecb2f09cb306e1c5490ebbdeb18c4"
PROTOCOL = "legacy_full_audio"
PROVENANCE = "known_full_audio_archive_member_sha256"
SOURCE_COLUMNS = ("track_id", "artist_id", "tempo_bpm", "pulse_clarity", "onbeat_support_deficit",
                  "status", "grid_status", "grid_reason", "pcm_sha256", "duration_seconds")
OUTPUT_COLUMNS = (*SOURCE_COLUMNS, "feature_protocol", "feature_protocol_origin", "source_feature_member_sha256")


def import_features(archive, output_dir):
    archive, output_dir = Path(archive), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Output directory already exists; choose a new run directory")
    archive_data = archive.read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_data)) as zipped:
        if sum(info.filename == MEMBER for info in zipped.infolist()) != 1:
            raise ValueError("The recognized feature member is missing or duplicated in the ZIP")
        raw = zipped.read(MEMBER)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != MEMBER_SHA256:
        raise ValueError("Legacy feature member SHA-256 mismatch; full-audio provenance is not established")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if not set(SOURCE_COLUMNS).issubset(reader.fieldnames or ()):
        raise ValueError("Recognized feature table schema mismatch")
    rows = []
    seen = set()
    for row in reader:
        if None in row or any(row.get(key) is None for key in SOURCE_COLUMNS):
            raise ValueError("Malformed recognized feature row")
        track_id = str(int(row["track_id"]))
        if track_id in seen:
            raise ValueError("Duplicate recognized track_id")
        seen.add(track_id)
        current = {key: row[key] for key in SOURCE_COLUMNS}
        current.update(track_id=track_id, feature_protocol=PROTOCOL,
                       feature_protocol_origin=PROVENANCE, source_feature_member_sha256=digest)
        rows.append(current)
    audit = {"schema_version": "legacy_full_audio_feature_import_v1", "archive_file_name": archive.name,
        "archive_sha256": hashlib.sha256(archive_data).hexdigest(), "source_member": MEMBER,
        "expected_member_sha256": MEMBER_SHA256, "actual_member_sha256": digest,
        "rows": len(rows), "feature_protocol": PROTOCOL, "feature_protocol_origin": PROVENANCE,
        "source_evidence": "Previously reviewed fma_support full-file FFmpeg extraction and whole-song PCM hash comparison; exact registered CSV bytes.",
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "grid_status_counts": dict(Counter(r["grid_status"] for r in rows)),
        "source_code_sha256": {"import_legacy_features.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "audio_reextracted": False, "features_recomputed": False,
        "labels_created": False, "other_models_used": False,
        "limitations": ["Historical saved full-audio features, not a fresh extraction.",
                       "The stored pcm_sha256 describes the entire audio, not the EDA Medium clip.",
                       "Excluded/hold rows are preserved for the downstream S-rule QC step."]}
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "features.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    audit["features_csv_sha256"] = hashlib.sha256((output_dir / "features.csv").read_bytes()).hexdigest()
    with (output_dir / "import_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        audit = import_features(args.archive, args.output_dir)
    except (OSError, ValueError, zipfile.BadZipFile, csv.Error) as exc:
        print("STOPPED: " + str(exc), file=sys.stderr)
        return 2
    print(f"Imported {audit['rows']} saved full-audio rows with exact source SHA-256 verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
