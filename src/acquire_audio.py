"""Resume original FMA range-download pipeline without touching supplied data.

Uses the supplied acquire.py's validated HTTP range and ZIP CRC routines.
Selects candidate tracks using metadata only; never uses labels or predictions.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, importlib.util, json, os, re, zipfile, zlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "data/original"
SEED = 42

def load_original():
    spec = importlib.util.spec_from_file_location("fma_original_acquire", ORIGINAL / "data/pipeline/acquire.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT.parent / "audio_cache")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--new-candidates", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="Seeded prefix; 0 downloads all selected tracks")
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--local-medium", type=Path)
    ap.add_argument("--local-metadata", type=Path)
    args = ap.parse_args()
    cache = args.cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    audio = cache / "audio"
    audio.mkdir(exist_ok=True)
    out = ROOT / "data/external"
    out.mkdir(parents=True, exist_ok=True)
    logdir = ROOT / "logs"
    logdir.mkdir(exist_ok=True)
    original = load_original()
    original.ROOT = cache
    zm = zipfile.ZipFile(args.local_metadata) if args.local_metadata else original.archive("fma_metadata.zip", "meta_tail")
    za = zipfile.ZipFile(args.local_medium) if args.local_medium else original.archive("fma_medium.zip", "medium_tail")
    infos = {int(Path(i.filename).stem): i for i in za.infolist() if re.search(r"/\d+\.mp3$", i.filename)}
    print("FMA Medium archive entries", len(infos), flush=True)
    for name in ["tracks.csv", "echonest.csv", "raw_tracks.csv"]:
        target = cache / name
        if not target.exists():
            info = next(i for i in zm.infolist() if i.filename.endswith("/" + name))
            target.write_bytes(original.entry_bytes(zm, info))
        print(name, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)
    tracks = pd.read_csv(cache / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    raw = pd.read_csv(cache / "raw_tracks.csv", usecols=["track_id","track_url","artist_url","license_url","track_file"])
    assert raw.track_id.is_unique
    raw = raw.set_index("track_id")
    oldmeta = pd.read_csv(ORIGINAL / "data/track_metadata.csv")
    ids = oldmeta.track_id.tolist()
    oldartists = set(oldmeta.artist_id)
    known = tracks.loc[tracks.index.intersection(sorted(infos))]
    cand = known.loc[~known.index.isin(ids) & ~known[("artist", "id")].isin(oldartists)]
    cand = cand.loc[cand[("track", "license")].fillna("").str.strip().ne("")]
    # A reproducible metadata-only random candidate pool, with at most one track per artist.
    cand = cand.sample(frac=1, random_state=SEED).drop_duplicates(("artist", "id")).head(args.new_candidates)
    newids = cand.index.tolist()
    selected = ids + newids
    rows = []
    now = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    def value(tid, group, key):
        return tracks.loc[tid, (group, key)] if (group, key) in tracks else None
    for tid in selected:
        rows.append(dict(track_id=int(tid), title=value(tid,"track","title"), artist=value(tid,"artist","name"),
                         artist_id=value(tid,"artist","id"), genre_top=value(tid,"track","genre_top"),
                         license=value(tid,"track","license"), track_url=raw.loc[tid,"track_url"],
                         artist_url=raw.loc[tid,"artist_url"], license_url=raw.loc[tid,"license_url"],
                         original_track_file=raw.loc[tid,"track_file"], fma_subset=value(tid,"set","subset"),
                         archive_member=infos[tid].filename, archive_url=original.BASE+"fma_medium.zip",
                         audio_role="modeling" if tid in set(ids) else "unseen_candidate", collected_at_kst=now))
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "fma_selected_metadata.csv", index=False)
    meta[meta.audio_role.eq("unseen_candidate")].to_csv(out / "fma_candidate_metadata.csv", index=False)
    # No target score is read to select candidates or audio acquisition order.
    order = pd.Series(selected).sample(frac=1, random_state=SEED).astype(int).tolist()
    if args.limit: order = order[:args.limit]
    audit = dict(collected_at_kst=now, seed=SEED, archive_track_count=len(infos),
                 original_modeling_count=len(ids), unseen_candidate_count=len(newids),
                 candidate_rule="seed42 shuffle; licensed Medium; outside all modeling IDs and all modeling artists; first track per artist; first N",
                 selected_count=len(order), source=original.BASE,
                 metadata_sha256={n:hashlib.sha256((cache/n).read_bytes()).hexdigest() for n in ["tracks.csv","echonest.csv","raw_tracks.csv"]},
                 whole_archive_sha1_verified=False,
                 integrity="Every fetched ZIP member is CRC32-checked by Python zipfile; HTTP Content-Range verified; MP3 SHA256 recorded")
    (out / "fma_acquisition_manifest.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    if args.metadata_only: return
    def fetch(tid):
        path = audio / f"{tid:06d}.mp3"
        try:
            status = "cached"
            cached_valid = False
            if path.exists():
                cached_bytes = path.read_bytes()
                cached_valid = len(cached_bytes) == infos[tid].file_size and (zlib.crc32(cached_bytes)&0xffffffff) == infos[tid].CRC
            if not cached_valid:
                data = original.entry_bytes(za, infos[tid])
                temporary = path.with_suffix(".part")
                temporary.write_bytes(data)
                temporary.replace(path)
                status = "downloaded"
            return dict(track_id=tid,status=status,bytes=path.stat().st_size,
                        mp3_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        zip_crc32=f"{infos[tid].CRC:08x}",
                        fetched_at_kst=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"))
        except Exception as e:
            return dict(track_id=tid,status="failed",error=f"{type(e).__name__}: {e}",fetched_at_kst=now)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex, (logdir / "audio_acquisition.jsonl").open("a",buffering=1) as log:
        futures = [ex.submit(fetch, tid) for tid in order]
        counts = {}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            row = future.result()
            log.write(json.dumps(row, ensure_ascii=False)+"\n")
            counts[row["status"]] = counts.get(row["status"],0)+1
            if i % 50 == 0 or i == len(futures): print("Downloaded", i, "/", len(futures), counts, flush=True)
    audit["this_run_status_counts"] = counts
    audit["completed_at_kst"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    (out / "fma_acquisition_manifest.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")

if __name__ == "__main__": main()
