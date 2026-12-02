"""Exact supplied 13 features plus fixed HPSS ratio and beat clarity.

See docs/features.md. Existing model data keeps the supplied 13 values. The
same functions can process legally obtained external audio with --audio-dir.
"""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, importlib.util, json, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy import fft, ndimage, signal
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fma_original_features", ROOT / "data/original/data/pipeline/extract_features.py")
original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(original)
FEATURES_13 = list(original.FEATURES)
NEW_FEATURES = ["percussive_energy_ratio", "beat_clarity"]
FEATURES = FEATURES_13 + NEW_FEATURES
SR, N, HOP = original.SR, original.N, original.HOP

def new_values(y):
    frames = sliding_window_view(y, N)[::HOP]
    z = fft.rfft(frames * original.WINDOW, axis=1)
    magnitude = np.abs(z).astype(np.float32)
    power = (magnitude ** 2).astype(np.float32)
    h = ndimage.median_filter(magnitude, size=(31,1), mode="reflect")
    p = ndimage.median_filter(magnitude, size=(1,31), mode="reflect")
    denominator = h.astype(np.float64)**2 + p.astype(np.float64)**2
    mh = np.divide(h.astype(np.float64)**2, denominator, out=np.full_like(denominator,.5), where=denominator>0)
    mp = 1.0 - mh
    weight = np.full(power.shape[1], 2.0)
    weight[[0,-1]] = 1.0
    eh = float(np.sum(power * mh**2 * weight, dtype=np.float64))
    ep = float(np.sum(power * mp**2 * weight, dtype=np.float64))
    if eh + ep <= 0: raise ValueError("zero_separated_energy")
    ratio = ep / (eh + ep)
    mel = power @ original.MEL.T
    db = 10 * np.log10(np.maximum(mel, 1e-12))
    onset = np.r_[0., np.maximum(np.diff(db, axis=0), 0).mean(axis=1)]
    centered = onset.astype(np.float64) - float(onset.mean())
    ac = signal.correlate(centered, centered, mode="full", method="fft")[len(centered)-1:]
    lo = int(np.ceil(60 * (SR/HOP) / 180))
    hi = int(np.floor(60 * (SR/HOP) / 60))
    clarity = float(np.max(ac[lo:hi+1] / ac[0])) if ac[0] > 1e-12 else 0.0
    return {"percussive_energy_ratio": ratio, "beat_clarity": clarity}

def decode(path):
    proc = subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-threads","1","-i",str(path),"-map","0:a:0","-t",str(original.MAX_SEC),"-ac","1","-ar",str(SR),"-f","f32le","pipe:1"],capture_output=True,timeout=35,check=True)
    y = np.frombuffer(proc.stdout, dtype="<f4")
    if len(y) < original.MIN_SEC * SR: raise ValueError("short_clip_less_than_25s")
    if not np.isfinite(y).all(): raise ValueError("nonfinite_pcm")
    return y, hashlib.sha256(proc.stdout).hexdigest()

def extract(path):
    path = Path(path)
    try:
        y, sha = decode(path)
        values = original.values(y)
        if not np.isfinite(values[2:]).all(): raise ValueError("nonfinite_original_features")
        # Match original export_dataset.py's out-of-range BPM postprocessing.
        if np.isfinite(values[0]) and not 55 <= values[0] <= 200:
            values[0] = values[1] = np.nan
        new = new_values(y)
        if not np.isfinite(list(new.values())).all(): raise ValueError("nonfinite_new_features")
        return dict(track_id=int(path.stem) if path.stem.isdigit() else path.stem,status="ok",duration_seconds=len(y)/SR,
                    extracted_at_kst=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                    pcm_sha256=sha,mp3_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    **{k:float(v) if np.isfinite(v) else None for k,v in zip(FEATURES_13,values)},**new)
    except Exception as e:
        error = getattr(e,"stderr",None)
        return dict(track_id=int(path.stem) if path.stem.isdigit() else path.stem,status="failed",
                    error=f"{type(e).__name__}: "+(error.decode(errors="replace")[:600] if error else str(e)))

def export(logpath, out, modeling=True):
    records = [json.loads(line) for line in logpath.read_text().splitlines() if line.strip()]
    if not records: return
    allrows = pd.DataFrame(records).drop_duplicates("track_id",keep="last")
    allrows.to_csv(out / "feature_extraction_audit.csv", index=False)
    ok = allrows[allrows.status.eq("ok")].copy()
    ok[["track_id",*FEATURES]].to_csv(out / "all_audio_features_15.csv", index=False, float_format="%.10g")
    if not modeling: return
    old = pd.read_csv(ROOT / "data/original/data/modeling_dataset.csv")
    meta = pd.read_csv(ROOT / "data/original/data/track_metadata.csv")
    joined = old.merge(ok[["track_id",*NEW_FEATURES]], on="track_id", how="inner", validate="one_to_one")
    joined[["track_id",*FEATURES,"danceability"]].to_csv(out / "modeling_dataset_15.csv", index=False, float_format="%.10g")
    fresh = ok.loc[~ok.track_id.isin(old.track_id)].copy()
    fresh[["track_id",*FEATURES]].to_csv(out / "candidate_features_15.csv", index=False, float_format="%.10g")
    checks = ok.merge(meta[["track_id","pcm_sha256"]], on="track_id", suffixes=("_new","_original"))
    re = ok.merge(old, on="track_id", suffixes=("_new","_original"))
    diff = {}
    for col in FEATURES_13:
        x = pd.to_numeric(re[col+"_new"],errors="coerce").to_numpy(float)
        y = re[col+"_original"].to_numpy(float)
        good = np.isfinite(x) & np.isfinite(y)
        diff[col] = dict(max_abs_difference=float(np.max(np.abs(x[good]-y[good]))) if good.any() else None,
                         missingness_mismatches=int(np.sum(np.isfinite(x)!=np.isfinite(y))))
    report = dict(updated_at_kst=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                  original_count=len(old),modeling_audio_succeeded=len(joined),new_candidate_succeeded=len(fresh),
                  extraction_status_counts={str(k):int(v) for k,v in allrows.status.value_counts().items()},
                  pcm_hash_compared=len(checks),pcm_hash_identical=int((checks.pcm_sha256_new==checks.pcm_sha256_original).sum()),
                  original_feature_verification=diff,original_13_csv_values_preserved=True,
                  parameters={"sample_rate":SR,"n_fft":N,"hop_length":HOP,"max_seconds":30,"min_seconds":25,
                              "peak_normalization":False,"hpss_kernel":[31,31],"hpss_mask_power":2,"hpss_boundary":"reflect",
                              "clarity_lag_min":15,"clarity_lag_max":43,"clarity_bpm_range":[60,180]},
                  python=sys.version.split()[0],versions={n:importlib.metadata.version(n) for n in ["numpy","scipy","pandas"]},
                  ffmpeg=subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0])
    (out / "feature_extraction_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print("Exported",len(joined),"modeling and",len(fresh),"candidate tracks",flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir",type=Path,default=ROOT.parent / "audio_cache/audio")
    ap.add_argument("--out",type=Path,default=ROOT / "data/processed")
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--watch",action="store_true",help="Poll downloads until --expected total or --idle-limit seconds")
    ap.add_argument("--expected",type=int,default=5758)
    ap.add_argument("--idle-limit",type=float,default=600)
    ap.add_argument("--external",action="store_true",help="Export external clips only, no FMA matching")
    ap.add_argument("--export-only",action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    logpath=args.out / "feature_extraction.jsonl"
    if args.export_only:
        export(logpath,args.out,not args.external);return
    seen=set()
    if logpath.exists():
        seen={str(json.loads(l)["track_id"]) for l in logpath.read_text().splitlines() if l.strip()}
    last=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool, logpath.open("a",buffering=1) as log:
        while True:
            allowed = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"} if args.external else {".mp3"}
            paths=sorted(p for p in args.audio_dir.iterdir() if p.suffix.lower() in allowed and str(int(p.stem) if p.stem.isdigit() else p.stem) not in seen)
            if paths:
                for row in pool.map(extract,paths,chunksize=1):
                    log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                    seen.add(str(row["track_id"]))
                    if len(seen)%50==0: print("Extracted",len(seen),"tracks",flush=True)
                last=time.monotonic()
                export(logpath,args.out,not args.external)
            if not args.watch or len(seen)>=args.expected or time.monotonic()-last>args.idle_limit: break
            time.sleep(3)
    if logpath.exists(): export(logpath,args.out,not args.external)

if __name__ == "__main__": main()
