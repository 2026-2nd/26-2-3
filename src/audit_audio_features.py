"""Verify audio/feature provenance; never evaluate or select predictive models."""
from pathlib import Path
import argparse, hashlib, json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()
    old = pd.read_csv(ROOT / "data/original/data/modeling_dataset.csv")
    oldmeta = pd.read_csv(ROOT / "data/original/data/track_metadata.csv")
    new = pd.read_csv(ROOT / "data/processed/modeling_dataset_15.csv")
    audit = pd.read_csv(ROOT / "data/processed/feature_extraction_audit.csv")
    meta = pd.read_csv(ROOT / "data/external/fma_selected_metadata.csv")
    candidate_meta = meta.loc[meta.audio_role.eq("unseen_candidate")]
    assert not set(candidate_meta.track_id) & set(old.track_id)
    assert not set(candidate_meta.artist_id) & set(oldmeta.artist_id)
    assert candidate_meta.artist_id.is_unique
    assert meta[["title","artist","license","track_url","license_url"]].notna().all().all()
    acquired = pd.DataFrame(json.loads(l) for l in (ROOT / "logs/audio_acquisition.jsonl").read_text().splitlines() if l.strip())
    acquired = acquired.drop_duplicates("track_id",keep="last")
    failed = audit.loc[audit.status.ne("ok"),["track_id","status","error"]].merge(
        meta[["track_id","title","artist","audio_role","archive_member","track_url","license","license_url"]],on="track_id",validate="one_to_one").merge(
        acquired[["track_id","mp3_sha256","bytes"]],on="track_id",validate="one_to_one")
    failed.to_csv(ROOT / "data/external/fma_audio_failures.csv",index=False)
    assert old.track_id.is_unique and new.track_id.is_unique and audit.track_id.is_unique
    joined = old.merge(new,on="track_id",suffixes=("_old","_new"),validate="one_to_one")
    same = {}
    for col in old.columns.drop("track_id"):
        x = joined[col+"_old"].to_numpy(float)
        y = joined[col+"_new"].to_numpy(float)
        same[col] = bool(np.array_equal(x,y,equal_nan=True))
    assert all(same.values()), "Original supplied numeric data changed"
    assert new[["percussive_energy_ratio","beat_clarity"]].notna().all().all()
    assert new.percussive_energy_ratio.between(0,1).all()
    assert new.beat_clarity.between(-1,1).all()
    checks = audit[audit.status.eq("ok")].merge(oldmeta[["track_id","pcm_sha256"]],on="track_id",suffixes=("_new","_old"))
    pcm_matches = bool((checks.pcm_sha256_new == checks.pcm_sha256_old).all())
    assert pcm_matches, "Original decoded audio changed"
    mp3 = audit[audit.status.eq("ok")].merge(acquired[["track_id","mp3_sha256"]],on="track_id",suffixes=("_extraction","_download"))
    assert (mp3.mp3_sha256_extraction == mp3.mp3_sha256_download).all()
    candidates = audit.loc[audit.status.eq("ok") & ~audit.track_id.isin(old.track_id)].copy()
    model_hashes = set(oldmeta.pcm_sha256)
    candidates["duplicate_model_pcm"] = candidates.pcm_sha256.isin(model_hashes)
    candidates = candidates.sort_values("track_id")
    candidates["duplicate_candidate_pcm"] = candidates.pcm_sha256.duplicated(keep="first")
    candidates["eligible_pcm"] = ~candidates.duplicate_model_pcm & ~candidates.duplicate_candidate_pcm
    candidates[["track_id","pcm_sha256","duplicate_model_pcm","duplicate_candidate_pcm","eligible_pcm"]].to_csv(ROOT / "data/processed/candidate_pcm_audit.csv",index=False)
    quality_rows = []
    feature_columns = [c for c in new.columns if c not in {"track_id","danceability"}]
    for group, frame in [("modeling",new),("unseen_candidate",candidates)]:
        for col in feature_columns:
            x = pd.to_numeric(frame[col],errors="coerce")
            quality_rows.append(dict(dataset_group=group,feature=col,total_count=len(x),valid_count=int(x.notna().sum()),
                                     missing_count=int(x.isna().sum()),minimum=float(x.min()),q1=float(x.quantile(.25)),
                                     median=float(x.median()),q3=float(x.quantile(.75)),maximum=float(x.max()),
                                     mean=float(x.mean()),std_ddof1=float(x.std(ddof=1))))
    pd.DataFrame(quality_rows).to_csv(ROOT / "data/processed/feature_quality_15.csv",index=False)
    source_manifest = ROOT / "data/external/fma_acquisition_manifest.json"
    manifest = json.loads(source_manifest.read_text())
    raw = ROOT.parent / "audio_cache/raw_tracks.csv"
    if raw.exists():
        manifest["metadata_sha256"]["raw_tracks.csv"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    manifest["track_urls_source"] = "raw_tracks.csv from official fma_metadata.zip; historical URLs, not liveness-checked"
    source_manifest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    result = dict(audited_at_kst=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                  original_rows=len(old),enhanced_rows=len(new),same_modeling_ids=set(old.track_id)==set(new.track_id),
                  supplied_numeric_columns_exactly_unchanged=same,
                  pcm_comparisons=len(checks),all_original_pcm_hashes_identical=pcm_matches,
                  mp3_download_vs_extraction_hash_comparisons=len(mp3),all_downloaded_mp3_hashes_identical=True,
                  all_new_features_finite=bool(np.isfinite(new[["percussive_energy_ratio","beat_clarity"]]).all().all()),
                  extraction_status_counts={str(k):int(v) for k,v in audit.status.value_counts().items()},
                  new_candidate_count=len(candidates),candidate_pcm_eligible=int(candidates.eligible_pcm.sum()),
                  original_candidate_track_overlap=0,original_candidate_artist_overlap=0,
                  candidate_artists_unique=True,selected_metadata_title_artist_license_urls_complete=True,
                  candidate_model_pcm_duplicates=int(candidates.duplicate_model_pcm.sum()),
                  candidate_internal_pcm_duplicates=int(candidates.duplicate_candidate_pcm.sum()),
                  candidate_selection_uses_labels=False,audit_computes_model_predictions=False,
                  data_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ["data/processed/modeling_dataset_15.csv","data/processed/candidate_features_15.csv","data/external/fma_selected_metadata.csv"]})
    if args.require_complete:
        assert result["same_modeling_ids"] and len(checks)==len(old), "Not all original audio clips processed"
        assert len(audit)==len(meta), "Not all selected tracks processed"
    (ROOT / "data/processed/audio_feature_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
