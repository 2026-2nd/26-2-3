"""Verify a finalized export against source labels and sampled audio."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from extract_features import FEATURES, ROOT, extract

def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--audio-samples',type=int,default=8)
    a=p.parse_args()
    d=pd.read_csv(a.output/'modeling_dataset.csv').set_index('track_id')
    m=pd.read_csv(a.output/'track_metadata.csv').set_index('track_id')
    e=pd.read_csv(ROOT/'raw'/'echonest.csv',header=[0,1,2],index_col=0)
    y=e[('echonest','audio_features','danceability')].reindex(d.index).to_numpy()
    np.testing.assert_allclose(d.danceability.to_numpy(),y,rtol=0,atol=6e-11)
    cand=pd.read_csv(ROOT/'raw'/'candidates.csv').set_index('track_id')
    assert np.array_equal(m.loc[d.index,'artist_id'],cand.loc[d.index,'artist_id'])
    assert np.array_equal(m.loc[d.index,'archive_member'],cand.loc[d.index,'archive_member'])
    ids=d.sample(n=min(a.audio_samples,len(d)),random_state=23).index.tolist()
    for i in ids:
        result=extract(ROOT/'audio'/f'{i:06d}.mp3')
        assert result['status']=='ok' and result['pcm_sha256']==m.loc[i,'pcm_sha256']
        if result['tempo_bpm'] is not None and not 55<=result['tempo_bpm']<=200:
            result['tempo_bpm']=result['beat_regularity']=None
        np.testing.assert_allclose(d.loc[i,list(FEATURES)].to_numpy(float),np.asarray([result[k] for k in FEATURES],dtype=float),rtol=6e-10,atol=1e-12,equal_nan=True)
    out={'source_labels_verified':len(d),'source_artist_and_archive_ids_verified':len(d),'sampled_mp3_reextractions':len(ids),'sampled_track_ids':ids,'audio_crc_check':'zipfile member reads validate CRC-32 at acquisition'}
    print(json.dumps(out))
    (a.output/'verification.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
