"""Reproduce the validation-only FMA Danceability pilot."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

SEED = 42
FEATURES = """tempo_bpm beat_regularity onset_density onset_strength_mean rms_mean rms_std
low_band_power_ratio spectral_centroid_mean spectral_bandwidth_mean spectral_rolloff_mean
zero_crossing_rate_mean spectral_flatness_mean mfcc2_mean""".split()
ROOT = Path(__file__).resolve().parent

def scores(y, p):
    return dict(mae=mean_absolute_error(y,p),rmse=float(np.sqrt(mean_squared_error(y,p))),r2=r2_score(y,p))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT/"data")
    ap.add_argument("--out", type=Path, default=ROOT/"results")
    ap.add_argument("--jobs",type=int,default=4)
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.data_dir/"modeling_dataset.csv")
    s=pd.read_csv(args.data_dir/"splits.csv")
    meta=pd.read_csv(args.data_dir/"track_metadata.csv",usecols=["track_id","artist_id","genre_top"])
    assert list(d)==["track_id",*FEATURES,"danceability"]
    assert all(t.track_id.is_unique for t in (d,s,meta))
    assert set(d.track_id)==set(s.track_id)==set(meta.track_id)
    d=d.merge(s,on="track_id",validate="one_to_one").merge(meta,on="track_id",validate="one_to_one")
    assert set(d.split)=={"train","validation","test"}
    assert d.groupby("artist_id").split.nunique().max()==1
    tr=d.loc[d.split=="train"]
    va=d.loc[d.split=="validation"]
    ytr=tr.danceability
    yva=va.danceability
    bpm=["tempo_bpm"]
    specs=[
        ("Dummy median","median",FEATURES,DummyRegressor(strategy="median")),
        ("BPM only","linear",bpm,make_pipeline(SimpleImputer(strategy="median"),LinearRegression())),
        ("BPM only","spline",bpm,make_pipeline(SimpleImputer(strategy="median"),SplineTransformer(n_knots=5,degree=3),Ridge(alpha=1.0))),
        ("Linear Regression","standardized",FEATURES,make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LinearRegression())),
    ]
    for depth,leaf in [(6,10),(12,5),(None,5)]:
        specs.append(("Random Forest",f"depth={depth}, leaf={leaf}",FEATURES,make_pipeline(SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,max_features=1.0,random_state=SEED,n_jobs=args.jobs))))
    boosted="XGBoost"
    try:
        from xgboost import XGBRegressor
    except ImportError:
        boosted="Histogram Gradient Boosting"
    for depth,n in [(2,200),(3,200),(4,300)]:
        if boosted=="XGBoost":
            m=XGBRegressor(objective="reg:squarederror",n_estimators=n,max_depth=depth,learning_rate=.05,subsample=.8,colsample_bytree=.8,tree_method="hist",random_state=SEED,n_jobs=args.jobs)
        else:
            m=HistGradientBoostingRegressor(max_iter=n,max_depth=depth,learning_rate=.05,early_stopping=False,random_state=SEED)
        specs.append((boosted,f"depth={depth}, trees={n}",FEATURES,make_pipeline(SimpleImputer(strategy="median"),m)))
    results=[]
    fitted={}
    chosen={}
    for family,config,cols,model in specs:
        model.fit(tr[cols],ytr)
        train_pred=model.predict(tr[cols])
        val_pred=model.predict(va[cols])
        a,b=scores(ytr,train_pred),scores(yva,val_pred)
        row=dict(model=family,config=config,n_features=0 if family=="Dummy median" else len(cols),
                 **{f"train_{k}":v for k,v in a.items()},**{f"validation_{k}":v for k,v in b.items()})
        results.append(row)
        fitted[(family,config)]=(model,cols,val_pred)
        if family not in chosen or b["mae"]<chosen[family]["validation_mae"]: chosen[family]=row
        print(f"{family:30} {config:24} train={a['mae']:.5f} validation={b['mae']:.5f}",flush=True)
    pd.DataFrame(results).to_csv(out/"all_trials.csv",index=False)
    comp=pd.DataFrame(chosen.values()).sort_values("validation_mae")
    comp.to_csv(out/"validation_comparison.csv",index=False)
    eligible=comp.loc[comp.n_features.eq(len(FEATURES))]
    best=eligible.iloc[0]
    model,cols,pred=fitted[(best.model,best.config)]
    ablation=[]
    for name, subset in [
        ("all 13 features",FEATURES),
        ("BPM only",["tempo_bpm"]),
        ("onset strength only",["onset_strength_mean"]),
        ("without onset strength",[x for x in FEATURES if x!="onset_strength_mean"]),
    ]:
        if subset==cols:
            vp=pred
        else:
            vp=clone(model).fit(tr[subset],ytr).predict(va[subset])
        ablation.append(dict(model=best.model,feature_set=name,n_features=len(subset),**scores(yva,vp)))
    pd.DataFrame(ablation).to_csv(out/"validation_ablation.csv",index=False)
    preds=va[["track_id","artist_id","genre_top","danceability"]].copy()
    for name,row in chosen.items():
        preds[name]=fitted[(name,row["config"])][2]
    preds.to_csv(out/"validation_predictions.csv",index=False)
    imp=permutation_importance(model,va[cols],yva,scoring="neg_mean_absolute_error",n_repeats=6,random_state=SEED,n_jobs=1)
    pi=pd.DataFrame({"feature":cols,"mae_increase_mean":imp.importances_mean,"mae_increase_std":imp.importances_std}).sort_values("mae_increase_mean",ascending=False)
    pi.to_csv(out/"validation_permutation_importance.csv",index=False)
    g=preds.assign(abs_error=np.abs(pred-yva.to_numpy())).groupby("genre_top",dropna=False).abs_error.agg(["count","mean"]).rename(columns={"mean":"mae"}).sort_values("count",ascending=False)
    g.to_csv(out/"validation_genre_errors.csv")
    fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    cc=comp.sort_values("validation_mae",ascending=False)
    ax[0].barh(cc.model,cc.validation_mae,color=["#c24a26" if m==best.model else "#3b6382" for m in cc.model])
    ax[0].set(xlabel="Validation MAE (lower is better)",title="Model comparison")
    ax[0].set_xlim(0,cc.validation_mae.max()*1.23)
    for i,v in enumerate(cc.validation_mae): ax[0].text(v+.003,i,f"{v:.3f}",va="center",fontsize=9)
    ax[1].scatter(yva,pred,s=9,alpha=.32,color="#3b6382",linewidths=0)
    ax[1].plot([0,1],[0,1],"--",color="#c24a26",lw=1)
    ax[1].set(xlabel="Observed Danceability",ylabel="Predicted Danceability",title=f"{best.model}: validation predictions",xlim=(0,1),ylim=(0,1))
    for a in ax: a.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"validation_overview.png",dpi=170)
    plt.close(fig)
    meta_out={"seed":SEED,"train_rows":len(tr),"validation_rows":len(va),"test_rows_reserved":int(d.split.eq("test").sum()),
              "test_evaluated":False,"winner_13_features":best.to_dict(),"boosted_model":boosted,
              "missing_bpm_in_validation":int(va.tempo_bpm.isna().sum()),
              "versions":{k:importlib.metadata.version(k) for k in ["numpy","pandas","scikit-learn","matplotlib"]}}
    if boosted=="XGBoost":
        import xgboost
        meta_out["versions"]["xgboost"]=xgboost.__version__
    (out/"run_summary.json").write_text(json.dumps(meta_out,indent=2)+"\n")
    print(comp.to_string(index=False))

if __name__=="__main__":
    main()
