"""Join existing split/artist metadata, frozen S labels and local audio paths.

This module never generates labels, regenerates splits, decodes audio or trains
a model. Outputs are local execution inputs and must not be committed publicly.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys

REFERENCE_SHA256 = 'd07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7'
RULE_VERSION = 'three_feature_equalweight_ecdf_clip30_v1'
LABEL_VERSION = 'beginner_binary_clip30_v1'
FEATURE_PROTOCOL = 'clip30_three_features_v1'
SPLITS = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
ID_RE = re.compile(r"[0-9]+(?:\.0+)?\Z")
HASH_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
MANIFEST_FIELDS = [
    "track_id", "artist_id", "split", "beginner_binary", "decision_status", "audio_path",
    "source_kind", "expected_source_sha256", "expected_pcm_sha256", "rule_version",
    "label_version", "reference_sha256", "feature_protocol", "source_url", "license",
    "selection_policy", "label_origin", "target",
]
EXCLUDED_FIELDS = ["track_id", "artist_id", "split", "reason", "detail"]


class ManifestError(ValueError):
    pass


def normalize_id(value, field="track_id"):
    raw = str(value).strip()
    if not ID_RE.fullmatch(raw):
        raise ManifestError(f"{field} must be a nonnegative integer ID: {raw!r}")
    return str(int(raw.split(".", 1)[0]))


def optional_hash(value, field):
    value = value.strip()
    if value and not HASH_RE.fullmatch(value):
        raise ManifestError(f"Invalid SHA-256 in {field}")
    return value.lower()


def read_table(path, required, role):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)) or any(not x or x != x.strip() for x in fields):
            raise ManifestError(f"{role}: empty, duplicate or whitespace-padded column names")
        missing = set(required) - set(fields)
        if missing:
            raise ManifestError(f"{role}: required columns missing: {', '.join(sorted(missing))}")
        rows, seen = [], set()
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ManifestError(f"{role}: malformed CSV row {line}")
            row = {k: v.strip() for k, v in row.items()}
            track_id = normalize_id(row["track_id"])
            if track_id in seen:
                raise ManifestError(f"{role}: duplicate normalized track_id {track_id}")
            seen.add(track_id)
            row["track_id"] = track_id
            rows.append(row)
    except UnicodeDecodeError as exc:
        raise ManifestError(f"{role}: expected UTF-8 CSV") from exc
    except csv.Error as exc:
        raise ManifestError(f"{role}: invalid CSV") from exc
    return rows, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                  "rows": len(rows), "columns": fields}


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare_manifest(audio_manifest, labels, splits, metadata, output_dir):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ManifestError("--output-dir already exists; use a new run directory")
    audio_rows, audio_info = read_table(audio_manifest, ("track_id", "audio_path", "source_kind"), "audio")
    label_rows, label_info = read_table(labels, ("track_id", "decision_status", "beginner_binary",
        "s_feature_protocol", "rule_version", "label_version", "reference_sha256"), "labels")
    split_rows, split_info = read_table(splits, ("track_id", "split"), "splits")
    metadata_rows, metadata_info = read_table(metadata, ("track_id", "artist_id"), "metadata")
    if not split_rows:
        raise ManifestError("The fixed split table is empty")
    universe = {r["track_id"] for r in split_rows}
    for role, rows in [("audio", audio_rows), ("labels", label_rows), ("metadata", metadata_rows)]:
        unknown = {r["track_id"] for r in rows} - universe
        if unknown:
            raise ManifestError(f"{role}: {len(unknown)} track IDs are absent from the fixed split table")
    meta = {r["track_id"]: r for r in metadata_rows}
    if universe != set(meta):
        raise ManifestError("Artist metadata is missing for one or more fixed-split tracks")
    artist_splits, split_aliases = {}, Counter()
    for row in split_rows:
        original = row["split"]
        if original not in SPLITS:
            raise ManifestError(f"Unknown fixed split: {original!r}")
        row["split"] = SPLITS[original]
        if original != row["split"]:
            split_aliases[original + "->" + row["split"]] += 1
        artist = normalize_id(meta[row["track_id"]]["artist_id"], "artist_id")
        meta[row["track_id"]]["artist_id"] = artist
        if artist in artist_splits and artist_splits[artist] != row["split"]:
            raise ManifestError(f"Artist {artist} crosses the existing fixed splits")
        artist_splits[artist] = row["split"]
        meta[row["track_id"]]["pcm_sha256"] = optional_hash(
            meta[row["track_id"]].get("pcm_sha256", ""), "metadata.pcm_sha256")
    audio = {}
    for row in audio_rows:
        if row["source_kind"] not in {"fma_clip", "full_track"}:
            raise ManifestError("source_kind must be explicitly fma_clip or full_track")
        if not row["audio_path"]:
            raise ManifestError("audio_path must not be blank")
        path = Path(row["audio_path"]).expanduser()
        if not path.is_absolute():
            path = Path(audio_info["path"]).parent / path
        row["audio_path"] = str(path.resolve())
        row["source_sha256"] = optional_hash(row.get("source_sha256", ""), "audio.source_sha256")
        row["pcm_sha256"] = optional_hash(row.get("pcm_sha256", ""), "audio.pcm_sha256")
        inherited = meta[row["track_id"]]["pcm_sha256"] if row["source_kind"] == "fma_clip" else ""
        if inherited and row["pcm_sha256"] and inherited != row["pcm_sha256"]:
            raise ManifestError("Audio and metadata PCM hashes disagree for an FMA clip")
        row["expected_pcm_sha256"] = row["pcm_sha256"] or inherited
        audio[row["track_id"]] = row
    label_map = {}
    provenance_policies = set()
    for row in label_rows:
        status = row["decision_status"]
        if status not in {"labeled", "hold", "not_selected"}:
            raise ManifestError(f"Unknown decision_status: {status!r}")
        if status == "labeled":
            if row["beginner_binary"] not in {"0", "1"}:
                raise ManifestError("A labeled row must have beginner_binary exactly 0 or 1")
            expected = {"s_feature_protocol": FEATURE_PROTOCOL, "rule_version": RULE_VERSION,
                        "label_version": LABEL_VERSION, "reference_sha256": REFERENCE_SHA256}
            for key, value in expected.items():
                if row[key] != value:
                    raise ManifestError(f"Labeled row differs from the frozen rule contract: {key}")
            policy = tuple(row.get(key, "") for key in ("selection_policy", "label_origin", "target"))
            if policy[0] == "none" and (not policy[1] or policy[2] != "s_rule_beginner_binary"):
                raise ManifestError("Independent S labels require their label_origin and S-rule target")
            provenance_policies.add(policy)
        elif row["beginner_binary"]:
            raise ManifestError("hold/not_selected rows must have blank binary labels")
        label_map[row["track_id"]] = row
    if len(provenance_policies) > 1:
        raise ManifestError("Mixed label selection policies/origins/targets are not allowed")
    eligible, excluded = [], []
    for split_row in split_rows:
        track_id = split_row["track_id"]
        label, sound = label_map.get(track_id), audio.get(track_id)
        reason, detail = "", ""
        if label is None:
            reason = "missing_label"
        elif label["decision_status"] != "labeled":
            reason = label["decision_status"]
            detail = label.get("decision_reason", "")
        elif sound is None:
            reason = "missing_audio_record"
        elif not Path(sound["audio_path"]).is_file():
            reason, detail = "audio_file_missing", sound["audio_path"]
        if reason:
            excluded.append({"track_id": track_id, "artist_id": meta[track_id]["artist_id"],
                             "split": split_row["split"], "reason": reason, "detail": detail})
            continue
        eligible.append({"track_id": track_id, "artist_id": meta[track_id]["artist_id"],
            "split": split_row["split"], "beginner_binary": label["beginner_binary"],
            "decision_status": "labeled", "audio_path": sound["audio_path"],
            "source_kind": sound["source_kind"], "expected_source_sha256": sound["source_sha256"],
            "expected_pcm_sha256": sound["expected_pcm_sha256"], "rule_version": RULE_VERSION,
            "label_version": LABEL_VERSION, "reference_sha256": REFERENCE_SHA256,
            "feature_protocol": FEATURE_PROTOCOL, "source_url": sound.get("source_url", ""),
            "license": sound.get("license", ""),
            "selection_policy": label.get("selection_policy", ""),
            "label_origin": label.get("label_origin", ""), "target": label.get("target", "")})
    # Known hashes are checked before exclusions can hide cross-split duplicates.
    split_by_id = {r["track_id"]: r["split"] for r in split_rows}
    for key in ("source_sha256", "expected_pcm_sha256"):
        mapping = {}
        for track_id, row in audio.items():
            value = row[key]
            if value and value in mapping and mapping[value] != split_by_id[track_id]:
                raise ManifestError(f"Known duplicate audio crosses fixed splits: {key}")
            if value:
                mapping[value] = split_by_id[track_id]
    counts = defaultdict(Counter)
    for row in eligible:
        counts[row["split"]][row["beginner_binary"]] += 1
    summary = {"schema_version": "cnn_manifest_preparation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prepared" if eligible else "no_eligible_rows",
        "inputs": {"audio_manifest": audio_info, "labels": label_info,
                   "splits": split_info, "metadata": metadata_info},
        "n_fixed_split_tracks": len(split_rows), "n_eligible": len(eligible), "n_excluded": len(excluded),
        "excluded_reasons": dict(sorted(Counter(r["reason"] for r in excluded).items())),
        "eligible_split_label_counts": {name: dict(sorted(counts[name].items())) for name in sorted(counts)},
        "split_name_normalisation": dict(split_aliases), "artist_overlap_across_splits": 0,
        "rule_version": RULE_VERSION, "label_version": LABEL_VERSION,
        "reference_sha256": REFERENCE_SHA256, "label_feature_protocol": FEATURE_PROTOCOL,
        "label_provenance_policy": dict(zip(("selection_policy", "label_origin", "target"),
            next(iter(provenance_policies)) if provenance_policies else ("", "", ""))),
        "split_regenerated": False, "labels_generated_or_imputed": False,
        "audio_decoded": False, "audio_hashes_recomputed": False,
        "notes": ["Outputs contain local paths and track-level data; keep them in local_only.",
                  "Known FMA clip PCM hashes are not inherited by full_track sources.",
                  "The S label and CNN audio use the same 30-second FMA clip; check PCM hashes.",
                  "This preparation is not model training or audio decoding validation."]}
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "manifest.csv", MANIFEST_FIELDS, eligible)
    write_csv(output_dir / "excluded.csv", EXCLUDED_FIELDS, excluded)
    summary["outputs_sha256"] = {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                                 for name in ("manifest.csv", "excluded.csv")}
    with (output_dir / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio-manifest", "labels", "splits", "metadata", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare_manifest(args.audio_manifest, args.labels, args.splits, args.metadata, args.output_dir)
    except (ManifestError, OSError) as exc:
        print("STOPPED: " + str(exc), file=sys.stderr)
        return 2
    print(f"Prepared {result['n_eligible']} labeled audio rows; excluded {result['n_excluded']}. See audit.json.")
    return 0 if result["n_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
