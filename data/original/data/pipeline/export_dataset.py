import argparse, hashlib, importlib.metadata, json, pathlib, subprocess, sys
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from extract_features import FEATURES, ROOT

SEED=42
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def splits(d, pilot_artists):
    x=d.reset_index(drop=True)
    rest=x.loc[~x.artist_id.isin(pilot_artists)].copy()
    assert rest.artist_id.nunique()>=12
    rng=np.random.default_rng(SEED)
    groups=rest.artist_id.to_numpy()
    allg=np.unique(groups)
    indices=np.arange(len(rest))
    total=len(x)
    # Search only over group membership and row counts, never over labels or scores.
    # The outer random candidates adjust group counts to account for protected train rows.
    frac=min(.65,max(.1,.30*total/len(rest)))
    best=None
    for t in range(128):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=int(rng.integers(2**31))).split(indices,groups=groups))
        br=rest.iloc[b]
        _,j=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=int(rng.integers(2**31))).split(br,groups=br.artist_id))
        test=br.iloc[j]
        val=br.drop(test.index)
        score=(len(test)/total-.15)**2+(len(val)/total-.15)**2
        if best is None or score<best[0]: best=(score,val.track_id,test.track_id)
    s=pd.DataFrame({'track_id':x.track_id,'split':'train'})
    s.loc[s.track_id.isin(best[1]),'split']='validation'
    s.loc[s.track_id.isin(best[2]),'split']='test'
    joined=x[['track_id','artist_id']].merge(s,validate='one_to_one')
    assert joined.groupby('artist_id').split.nunique().max()==1
    assert set(joined.loc[joined.artist_id.isin(pilot_artists),'split']) <= {'train'}
    assert set(s.split)=={'train','validation','test'}
    return s

def main():
    a=argparse.ArgumentParser()
    a.add_argument('out',type=pathlib.Path)
    a.add_argument('--min-rows',type=int,default=1000)
    a.add_argument('--prefix',type=int,default=0,help='optional seed-42 candidate prefix; zero uses all candidates')
    a.add_argument('--allow-pending',action='store_true')
    args=a.parse_args()
    out=args.out
    cand=pd.read_csv(ROOT/'raw'/'candidates.csv')
    all_cand_count=len(cand)
    if args.prefix: cand=cand.sample(frac=1,random_state=SEED).head(args.prefix).sort_values('track_id')
    log=ROOT/'extraction.jsonl'
    txt=log.read_text()
    if not txt.endswith('\n'): txt=txt.rpartition('\n')[0]
    rows=pd.DataFrame(json.loads(l) for l in txt.splitlines() if l)
    assert rows.track_id.is_unique
    assert cand.track_id.is_unique and np.isfinite(cand.danceability).all() and cand.danceability.between(0,1).all()
    m=cand.merge(rows,on='track_id',how='left',validate='one_to_one').sort_values('track_id')
    m['status']=m.status.fillna('pending')
    acq_log=ROOT/'acquisition.log'
    failure_map={}
    if acq_log.exists():
        for l in acq_log.read_text().splitlines():
            k,sep,v=l.partition('\t')
            if sep and k.isdigit():
                if v.startswith('error:'): failure_map[int(k)]=v
                else: failure_map.pop(int(k),None)
    mask=m.status.eq('pending')&m.track_id.isin(failure_map)
    m.loc[mask,'status']='download_failed'
    if 'reason' not in m: m['reason']=None
    m.loc[mask,'reason']=m.loc[mask,'track_id'].map(failure_map)
    no_license=m.status.eq('ok') & m.license.fillna('').str.strip().eq('')
    m.loc[no_license,'status']='missing_track_license'
    m.loc[no_license,'reason']='no_track_license_label_in_FMA_metadata'
    orig=m[m.status.eq('ok')].copy()
    dup=orig[orig.pcm_sha256.duplicated(keep='first')]
    kept=orig.drop_duplicates('pcm_sha256').copy()
    canonical=kept.set_index('pcm_sha256').track_id
    m.loc[m.track_id.isin(dup.track_id),'status']='duplicate_pcm'
    m.loc[m.track_id.isin(dup.track_id),'reason']='exact_decoded_pcm_duplicate'
    m['duplicate_of']=m.pcm_sha256.map(canonical).where(m.status.eq('duplicate_pcm')).astype('Int64')
    if not args.allow_pending and (m.status.eq('pending')).any():
        raise ValueError(f'{m.status.eq("pending").sum()} still pending')
    assert len(kept)>=args.min_rows
    # The fractional peak fit can overshoot the discrete search boundary slightly.
    # A value outside the declared BPM range is treated as an untrusted beat estimate.
    bpm_outside=kept.tempo_bpm.notna() & ~kept.tempo_bpm.between(55,200)
    kept.loc[bpm_outside,['tempo_bpm','beat_regularity']]=np.nan
    X=kept[FEATURES].astype(float)
    assert list(X.columns)==FEATURES and len(FEATURES)==13
    assert not np.isinf(X).any().any()
    assert X.drop(columns=['tempo_bpm','beat_regularity']).notna().all().all()
    assert (X.nunique()>1).all()
    assert X['tempo_bpm'].dropna().between(55,200).all()
    assert X['beat_regularity'].dropna().between(0,1).all()
    for col in ['low_band_power_ratio','zero_crossing_rate_mean','spectral_flatness_mean']:
        assert X[col].between(0,1+1e-6).all()
    assert kept.pcm_sha256.is_unique and kept.track_id.is_unique
    pilot=pd.read_csv(ROOT/'pilot_track_ids.csv')
    pilots=cand[cand.track_id.isin(pilot.track_id)]
    # Resolve pilot artist from the full source, including pilot tracks outside a partial prefix.
    full=pd.read_csv(ROOT/'raw'/'candidates.csv',usecols=['track_id','artist_id'])
    pilot_artists=set(full.loc[full.track_id.isin(pilot.track_id),'artist_id'])
    s=splits(kept,pilot_artists)
    out.mkdir(parents=True,exist_ok=True)
    kept[['track_id',*FEATURES,'danceability']].to_csv(out/'modeling_dataset.csv',index=False,float_format='%.10g')
    s.to_csv(out/'splits.csv',index=False)
    kept[['track_id','artist_id','genre_top','license','fma_subset','archive_member','duration_seconds','pcm_sha256']].to_csv(out/'track_metadata.csv',index=False)
    m[['track_id','artist_id','fma_subset','archive_member','status','reason','duplicate_of']].to_csv(out/'extraction_audit.csv',index=False)
    pd.DataFrame({'feature':FEATURES,'missing_count':X.isna().sum().to_numpy(),'missing_pct':(100*X.isna().mean()).to_numpy(),'min':X.min().to_numpy(),'median':X.median().to_numpy(),'max':X.max().to_numpy()}).to_csv(out/'feature_quality.csv',index=False)
    j=kept.merge(s,on='track_id',validate='one_to_one')
    by=j.groupby('split').agg(tracks=('track_id','size'),artists=('artist_id','nunique'))
    by.to_csv(out/'split_summary.csv')
    np_vers={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn']}
    ff=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0]
    now=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
    rec=dict(built_at_kst=now,source_candidate_count=all_cand_count,selected_candidates=len(cand),selection=('seed_42_prefix' if args.prefix else 'full_candidate_list'),status_counts={k:int(v) for k,v in m.status.value_counts().items()},n_tracks=len(kept),bpm_outside_range_marked_missing=int(bpm_outside.sum()),artists=int(kept.artist_id.nunique()),features=FEATURES,missing_counts={k:int(v) for k,v in X.isna().sum().items()},splits=by.to_dict(orient='index'),pilot_artists_protected=len(pilot_artists),target_summary={k:float(v) for k,v in kept.danceability.describe().items()},genre_counts={str(k):int(v) for k,v in kept.genre_top.fillna('(missing)').value_counts().items()},metadata_sha256={k:digest(ROOT/'raw'/k) for k in ['tracks.csv','echonest.csv']},python=sys.version.split()[0],packages=np_vers,ffmpeg=ff)
    (out/'dataset_audit.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:rec[k] for k in ['selected_candidates','status_counts','n_tracks','artists','missing_counts','splits','target_summary']},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
