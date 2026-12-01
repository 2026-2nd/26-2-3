"""Verify fitted artifacts use training-only preprocessing and no held-out IDs."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-name',default='');a=ap.parse_args();out=ROOT/'results'/('modeling_'+a.run_name if a.run_name else 'modeling')
    splits=pd.read_csv(ROOT/'data/original/data/splits.csv');test_ids=set(splits.loc[splits.split.eq('test'),'track_id']);rows=[]
    for r in json.loads((out/'model_registry.json').read_text()):
        b=joblib.load(ROOT/r['path']);m=b['model'];cols=b['features'];d=pd.read_csv(ROOT/r['dataset']).merge(splits,on='track_id',validate='one_to_one');tr=d[d.split.eq('train')]
        row={'id':r['id'],'train_id_match':set(b['train_track_ids'])==set(tr.track_id),'target_excluded':'danceability' not in cols,'test_id_overlap_with_fit':len(set(b['train_track_ids'])&test_ids)}
        assert row['train_id_match'] and row['target_excluded'] and row['test_id_overlap_with_fit']==0
        if hasattr(m,'steps') and hasattr(m[0],'statistics_'):
            row['imputer_matches_train_medians']=bool(np.allclose(m[0].statistics_,tr[cols].median().to_numpy(),equal_nan=True));assert row['imputer_matches_train_medians']
        if hasattr(m,'steps') and len(m.steps)==3 and hasattr(m[1],'mean_'):
            row['scaler_matches_train_mean']=bool(np.allclose(m[1].mean_,m[0].transform(tr[cols]).mean(axis=0)));assert row['scaler_matches_train_mean']
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'preprocessing_verification.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
