"""Download the pinned public Spotify feature snapshot and audit duplicates.

This snapshot supplies externally measured scores for descriptive analysis only.
It is never used to fit the Echo Nest regression model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import unicodedata
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVISION = "635b034f69257814eff850a5c2b3346fe458134f"
SOURCE = f"https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/{REVISION}/dataset.csv"
SHA256 = "b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd"


def normalize(value):
    """Preserve every script; ASCII-only transliteration creates false joins."""
    s = unicodedata.normalize("NFKD", str(value)).casefold()
    return "".join(c for c in s if c.isalnum() and not unicodedata.combining(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--directory", type=Path, default=ROOT / "data/external")
    args = ap.parse_args()
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    path = out / "spotify_tracks_raw.csv"
    if not path.exists():
        with urllib.request.urlopen(SOURCE, timeout=90) as src, path.with_suffix(".part").open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
        path.with_suffix(".part").replace(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != SHA256:
        raise ValueError(f"Snapshot mismatch: expected {SHA256}, observed {sha}")
    raw = pd.read_csv(path)
    d = raw.dropna(subset=["track_id", "track_name", "artists", "danceability"]).copy()
    if not d.danceability.between(0, 1).all():
        raise ValueError("Out-of-range Spotify scores")
    cols = ["danceability", "tempo", "duration_ms", "track_name", "artists"]
    conflicts = {c: int((d.groupby("track_id")[c].nunique() > 1).sum()) for c in cols}
    popularity_conflicts = int((d.groupby("track_id").popularity.nunique() > 1).sum())
    if any(conflicts.values()):
        raise ValueError(f"Conflicting data for an ID: {conflicts}")
    genres = d.groupby("track_id").track_genre.agg(lambda x: ";".join(sorted(set(x))))
    d = d.drop_duplicates("track_id", keep="first").copy()
    d["all_genres"] = d.track_id.map(genres)
    d["artist_key"] = d.artists.map(normalize)
    d["title_key"] = d.track_name.map(normalize)
    excluded_empty_keys = int((d.artist_key.eq("") | d.title_key.eq("")).sum())
    d = d.loc[d.artist_key.ne("") & d.title_key.ne("")].copy()
    d["recording_key"] = d.artist_key + "|" + d.title_key
    # Reissues may have different IDs. Retain the first source row deterministically;
    # neither the score nor popularity determines which representative is kept.
    recording = d.drop_duplicates("recording_key", keep="first").copy()
    d.to_csv(out / "spotify_unique_ids.csv", index=False)
    recording.to_csv(out / "spotify_recording_units.csv", index=False)
    manifest = {
        "source_url": SOURCE,
        "revision": REVISION,
        "sha256": sha,
        "retrieved_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "raw_rows": len(raw),
        "excluded_missing_metadata": len(raw) - len(raw.dropna(subset=["track_id", "track_name", "artists", "danceability"])),
        "unique_track_ids": len(d),
        "unique_recording_units": len(recording),
        "genres_observed": int(raw.track_genre.nunique()),
        "genres_claimed_by_dataset_card": 125,
        "id_conflicts": conflicts,
        "popularity_conflict_ids": popularity_conflicts,
        "popularity_rule": "First source row per ID, including when repeated genre entries have different popularity; not resolved using danceability",
        "excluded_empty_normalized_keys": excluded_empty_keys,
        "license_as_declared_by_publisher": "bsd (dataset card; no separate full license text in repository)",
        "score_origin": "Publisher reports collection from Spotify Web API; historical snapshot, not freshly queried Spotify scores",
        "sampling_limitation": "Convenience collection across genres; not a probability sample of all music or all Spotify tracks",
        "deduplication": "TrackID then Unicode normalized exact artist+title (version words retained); first original source row, no outcome-based selection",
    }
    (out / "spotify_cleaning_audit.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
