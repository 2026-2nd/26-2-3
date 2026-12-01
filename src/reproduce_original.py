"""Rerun the untouched supplied 13-feature experiment and compare every metric."""
import argparse,json,subprocess,sys
from pathlib import Path
import pandas as pd
import xgboost  # Fail explicitly if unavailable; never silently label a substitute XGBoost.
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'results/reproduction');ap.add_argument('--jobs',type=int,default=2);a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,str(ROOT/'data/original/run_modeling.py'),'--data-dir',str(ROOT/'data/original/data'),'--out',str(out),'--jobs',str(a.jobs)],check=True)
    old=pd.read_csv(ROOT/'data/original/results/validation_comparison.csv');new=pd.read_csv(out/'validation_comparison.csv');merged=old.merge(new,on='model',suffixes=('_original','_rerun'),validate='one_to_one')
    assert len(merged)==len(old)==len(new)
    rows=[]
    for _,r in merged.iterrows():
        for m in ['train_mae','train_rmse','train_r2','validation_mae','validation_rmse','validation_r2']:
            rows.append({'model':r.model,'metric':m,'original':r[m+'_original'],'rerun':r[m+'_rerun'],'absolute_difference':abs(r[m+'_original']-r[m+'_rerun'])})
    result=pd.DataFrame(rows);result.to_csv(out/'numeric_reproduction_check.csv',index=False)
    print('Maximum absolute metric difference:',result.absolute_difference.max())
if __name__=='__main__':main()
