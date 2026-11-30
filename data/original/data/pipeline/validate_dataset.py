import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from extract_features import FEATURES

def check(path):
    d=pd.read_csv(path/'modeling_dataset.csv')
    s=pd.read_csv(path/'splits.csv')
    m=pd.read_csv(path/'track_metadata.csv')
    audit=json.loads((path/'dataset_audit.json').read_text())
    assert list(d)==['track_id',*FEATURES,'danceability']
    assert len(d)>=1000 and len(d)==audit['n_tracks']
    assert all(x.track_id.is_unique for x in [d,s,m])
    assert set(d.track_id)==set(s.track_id)==set(m.track_id)
    assert m.pcm_sha256.is_unique
    assert d.danceability.between(0,1).all()
    assert m.duration_seconds.between(25,30).all()
    v=d.merge(s,validate='one_to_one').merge(m,validate='one_to_one')
    assert set(v.split)=={'train','validation','test'}
    assert v.groupby('artist_id').split.nunique().max()==1
    x=v[FEATURES]
    assert not np.isinf(x).any().any()
    assert x.drop(columns=['tempo_bpm','beat_regularity']).notna().all().all()
    train=x.loc[v.split.eq('train')]
    z=SimpleImputer(strategy='median').fit(train)
    scaler=StandardScaler().fit(z.transform(train))
    assert len(z.statistics_)==13 and np.isfinite(z.statistics_).all()
    for name in ['train','validation','test']:
        a=scaler.transform(z.transform(x.loc[v.split.eq(name)]))
        assert a.shape[1]==13 and np.isfinite(a).all()
    print(f'Validated {len(d)} tracks, {len(FEATURES)} features, {m.artist_id.nunique()} disjoint-group artists.')
    print(v.groupby('split').agg(tracks=('track_id','size'),artists=('artist_id','nunique')).to_string())

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('path',type=Path)
    check(a.parse_args().path)
