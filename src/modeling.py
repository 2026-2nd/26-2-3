"""Reproducible FMA validation selection, fixed-condition ablation and sealed test.

Commands (from project root):
  python src/modeling.py fit
  python src/modeling.py augment --dataset data/processed/modeling_dataset_15.csv
  python src/modeling.py freeze
  python src/modeling.py test

The test command is deliberately separate; it requires the freeze manifest.
All models and preprocessing are fitted on the original training split only.
"""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, json, platform, sys, time, warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/modeling'
MODELS = ROOT/'models'
BASE = ROOT/'data/original/data'
SEED = 42
FEATURES = '''tempo_bpm beat_regularity onset_density onset_strength_mean rms_mean rms_std low_band_power_ratio spectral_centroid_mean spectral_bandwidth_mean spectral_rolloff_mean zero_crossing_rate_mean spectral_flatness_mean mfcc2_mean'''.split()
NEW_FEATURES = ['percussive_energy_ratio', 'beat_clarity']


def timestamp(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str)+'\n')
def scores(y, p):
    return {'mae':float(mean_absolute_error(y,p)), 'rmse':float(np.sqrt(mean_squared_error(y,p))), 'r2':float(r2_score(y,p))}
def versions():
    v={'python':platform.python_version()}
    for p in ['numpy','pandas','scipy','scikit-learn','matplotlib','xgboost-cpu','shap','joblib']:
        try:v[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:v[p]=None
    return v


def load_data(dataset=None):
    d=pd.read_csv(dataset or BASE/'modeling_dataset.csv')
    s=pd.read_csv(BASE/'splits.csv')
    meta=pd.read_csv(BASE/'track_metadata.csv')
    assert d.track_id.is_unique and s.track_id.is_unique and meta.track_id.is_unique
    assert set(d.track_id)<=set(s.track_id)==set(meta.track_id)
    assert set(FEATURES+['danceability']).issubset(d.columns)
    d=d.merge(s, on='track_id', validate='one_to_one').merge(meta, on='track_id', validate='one_to_one')
    assert d.groupby('artist_id').split.nunique().max()==1
    assert set(d.split)=={'train','validation','test'}
    return d


def candidates(jobs=2):
    items=[('Dummy median','median',FEATURES,DummyRegressor(strategy='median')),
           ('BPM only','linear',['tempo_bpm'],make_pipeline(SimpleImputer(strategy='median'),LinearRegression())),
           ('BPM only','spline',['tempo_bpm'],make_pipeline(SimpleImputer(strategy='median'),SplineTransformer(n_knots=5,degree=3),Ridge(alpha=1.0))),
           ('Linear Regression','standardized',FEATURES,make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearRegression()))]
    for depth,leaf in [(6,10),(12,5),(None,5),(12,10)]:
        items.append(('Random Forest',f'depth={depth},leaf={leaf}',FEATURES,make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,max_features=1.0,random_state=SEED,n_jobs=jobs))))
    for depth,n,lr,child,reg in [(2,200,.05,1,1),(3,200,.05,1,1),(4,300,.05,1,1),(3,600,.03,1,1),(4,600,.03,1,1),(5,500,.03,5,5),(4,600,.03,5,5),(3,900,.03,5,5)]:
        c=f'depth={depth},trees={n},lr={lr},child={child},lambda={reg}'
        m=XGBRegressor(objective='reg:squarederror',n_estimators=n,max_depth=depth,learning_rate=lr,min_child_weight=child,reg_lambda=reg,subsample=.8,colsample_bytree=.8,tree_method='hist',random_state=SEED,n_jobs=jobs)
        items.append(('XGBoost',c,FEATURES,make_pipeline(SimpleImputer(strategy='median'),m)))
    for hidden,alpha,solver in [((32,),.001,'adam'),((64,32),.001,'adam'),((64,32),.1,'adam'),((32,),.1,'lbfgs')]:
        c=f'hidden={hidden},alpha={alpha},solver={solver}'
        m=MLPRegressor(hidden_layer_sizes=hidden,alpha=alpha,solver=solver,learning_rate_init=.001,max_iter=600,early_stopping=False,tol=1e-5,n_iter_no_change=30,max_fun=30000,random_state=SEED)
        items.append(('MLP',c,FEATURES,make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m)))
    return items


def evaluate_fit(model, cols, tr, va, family, config, **extra):
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as ww:
        warnings.simplefilter('always')
        model.fit(tr[cols],tr.danceability)
    ptr=model.predict(tr[cols]); pva=model.predict(va[cols])
    row=dict(model=family,config=config,n_features=0 if family=='Dummy median' else len(cols),
             n_train=len(tr),n_validation=len(va),fit_seconds=time.perf_counter()-t,
             **{f'train_{k}':v for k,v in scores(tr.danceability,ptr).items()},
             **{f'validation_{k}':v for k,v in scores(va.danceability,pva).items()},**extra)
    row['fit_warnings']=' | '.join(sorted(set(str(w.message) for w in ww)))
    print(f'{family} | {config} | val MAE={row["validation_mae"]:.6f}, R2={row["validation_r2"]:.6f}',flush=True)
    return row,pva


def save_bundle(name, model, cols, row, tr):
    bundle={'model':model,'features':list(cols),'selection':row,'train_track_ids':tr.track_id.tolist(),'seed':SEED,'trained_at_kst':timestamp(),'training_split':'train_only'}
    path=MODELS/f'{name}.joblib';joblib.dump(bundle,path,compress=3)
    if hasattr(model,'steps') and isinstance(model.steps[-1][1],XGBRegressor):model.steps[-1][1].save_model(MODELS/f'{name}.json')
    return str(path.relative_to(ROOT))


def fit_baselines(jobs):
    if (OUT/'frozen_experiment.json').exists():raise RuntimeError('This run is frozen; use --run-name for a separate reproduction run.')
    OUT.mkdir(parents=True,exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True)
    d=load_data();tr=d[d.split=='train'];va=d[d.split=='validation']
    audit={'created_kst':timestamp(),'seed':SEED,'versions':versions(),'dataset_sha256':sha(BASE/'modeling_dataset.csv'),'splits_sha256':sha(BASE/'splits.csv'),'split_rows':d.groupby('split').size().to_dict(),'artist_counts':d.groupby('split').artist_id.nunique().to_dict(),'artist_overlap':0,'target_in_features':False,'imputation_fit_split':'train_only','scaling_fit_split':'train_only','test_evaluated':False,'selection_metric':'validation_mae','clipping_predictions':False,'MLP_internal_validation':False}
    write_json(OUT/'run_audit.json',audit)
    trials=[];chosen={};preds=va[['track_id','artist_id','genre_top','danceability']].copy();registry=[]
    for family,config,cols,model in candidates(jobs):
        row,pv=evaluate_fit(model,cols,tr,va,family,config)
        trials.append(row);pd.DataFrame(trials).to_csv(OUT/'all_trials.csv',index=False)
        if family not in chosen or row['validation_mae']<chosen[family][0]['validation_mae']:
            chosen[family]=(row,model,cols,pv)
    for i,(family,(row,model,cols,pv)) in enumerate(chosen.items()):
        key=f'baseline_{family.lower().replace(" ","_")}'
        path=save_bundle(key,model,cols,row,tr)
        registry.append({'id':key,'path':path,'dataset':str((BASE/'modeling_dataset.csv').relative_to(ROOT)),'features':cols,'family':family,'condition':'A13' if len(cols)==13 else 'baseline','validation_mae':row['validation_mae']})
        preds[family]=pv
    comp=pd.DataFrame([v[0] for v in chosen.values()]).sort_values('validation_mae')
    comp.to_csv(OUT/'validation_comparison.csv',index=False);preds.to_csv(OUT/'validation_predictions.csv',index=False)
    winner=comp[(comp.n_features==13)&(comp.model!='Dummy median')].iloc[0]
    write_json(OUT/'baseline_selection.json',{'selection_metric':'validation_mae','winner':winner.to_dict(),'test_evaluated':False,'registry':registry,'candidate_plan':[{'family':a,'config':b,'features':c} for a,b,c,_ in candidates(jobs)]})
    write_json(OUT/'model_registry.json',registry)
    fixed_ablation(dataset=BASE/'modeling_dataset.csv',kind='original13')


def feature_sets(available):
    out={'A13':FEATURES,'A12_without_onset':[c for c in FEATURES if c!='onset_strength_mean'],'D_onset_only':['onset_strength_mean'],'E_BPM_only':['tempo_bpm']}
    if all(c in available for c in NEW_FEATURES):
        out={'A13':FEATURES,'B15':FEATURES+NEW_FEATURES,'C14_without_onset':[c for c in FEATURES+NEW_FEATURES if c!='onset_strength_mean'],'D_onset_only':['onset_strength_mean'],'E_BPM_only':['tempo_bpm'],'A12_without_onset':[c for c in FEATURES if c!='onset_strength_mean'],'A14_plus_percussive':FEATURES+[NEW_FEATURES[0]],'A14_plus_beat_clarity':FEATURES+[NEW_FEATURES[1]]}
    return out


def fixed_ablation(dataset,kind):
    if (OUT/'frozen_experiment.json').exists():raise RuntimeError('This run is frozen; use --run-name for a separate reproduction run.')
    sel=json.loads((OUT/('augmented_selection.json' if kind=='augmented15' else 'baseline_selection.json')).read_text())
    family=sel['winner']['model'];base=next(x for x in sel['registry'] if x['family']==family)
    bundle=joblib.load(ROOT/base['path']); d=load_data(dataset);tr=d[d.split=='train'];va=d[d.split=='validation']
    conditions=feature_sets(d.columns)
    rows=[];pred=va[['track_id','artist_id','genre_top','danceability']].copy()
    reg=json.loads((OUT/'model_registry.json').read_text());reg=[r for r in reg if r.get('experiment')!=kind]
    for key,cols in conditions.items():
        model=clone(bundle['model'])
        row,pv=evaluate_fit(model,cols,tr,va,family,sel['winner']['config'],condition=key,experiment=kind)
        path=save_bundle(f'{kind}_{key}',model,cols,row,tr)
        reg.append({'id':f'{kind}_{key}','path':path,'dataset':str(Path(dataset).resolve().relative_to(ROOT)),'features':cols,'family':family,'condition':key,'experiment':kind,'validation_mae':row['validation_mae']})
        rows.append(row);pred[key]=pv
    pd.DataFrame(rows).to_csv(OUT/f'{kind}_validation_ablation.csv',index=False)
    pred.to_csv(OUT/f'{kind}_validation_predictions.csv',index=False)
    write_json(OUT/f'{kind}_audit.json',{'created_kst':timestamp(),'dataset_sha256':sha(dataset),'n_rows':len(d),'split_rows':d.groupby('split').size().to_dict(),'conditions':conditions,'family':family,'model_params':bundle['model'].get_params(deep=False),'test_evaluated':False,'same_train_validation_ids_for_all_conditions':True,'comparison_type':('fixed family/config selected from four family transfers on matched A13/B15 validation; hyperparameters originally tuned on A13' if kind=='augmented15' else 'fixed hyperparameters selected with original A13 validation')})
    write_json(OUT/'model_registry.json',reg)


def augment(dataset):
    """Transfer the tuned A13 family configurations, without retuning, to B15.

    Family+feature selection uses only validation. Both A13 and B15 are trained
    on the same successful-extraction rows, so a partial data set stays fair.
    """
    if (OUT/'frozen_experiment.json').exists():raise RuntimeError('Frozen run; choose a new --run-name.')
    d=load_data(dataset);tr=d[d.split=='train'];va=d[d.split=='validation']
    assert d[NEW_FEATURES].notna().all().all(), 'Only completely extracted rows are eligible for the matched comparison.'
    original=pd.read_csv(BASE/'modeling_dataset.csv').set_index('track_id')
    assert np.allclose(d.set_index('track_id')[FEATURES+['danceability']],original.loc[d.track_id,FEATURES+['danceability']],equal_nan=True), 'Original feature/target values must be preserved.'
    sel=json.loads((OUT/'baseline_selection.json').read_text())
    registry=json.loads((OUT/'model_registry.json').read_text());registry=[r for r in registry if r.get('experiment')!='family_transfer15']
    rows=[];transfer=[];pred=va[['track_id','artist_id','genre_top','danceability']].copy()
    for r in sel['registry']:
        if r['family'] in ['Dummy median','BPM only']:continue
        b=joblib.load(ROOT/r['path'])
        for condition,cols in [('A13',FEATURES),('B15',FEATURES+NEW_FEATURES)]:
            model=clone(b['model']);row,pv=evaluate_fit(model,cols,tr,va,r['family'],b['selection']['config'],condition=condition,experiment='family_transfer15')
            key=f'transfer15_{r["family"].lower().replace(" ","_")}_{condition}'
            path=save_bundle(key,model,cols,row,tr)
            record={'id':key,'path':path,'dataset':str(Path(dataset).resolve().relative_to(ROOT)),'features':cols,'family':r['family'],'condition':condition,'experiment':'family_transfer15','validation_mae':row['validation_mae']}
            registry.append(record);transfer.append(record);rows.append(row);pred[r['family']+' '+condition]=pv
    comp=pd.DataFrame(rows).sort_values('validation_mae');comp.to_csv(OUT/'family_transfer15_validation_comparison.csv',index=False);pred.to_csv(OUT/'family_transfer15_validation_predictions.csv',index=False)
    winner=comp.iloc[0]
    # Registry order puts A13 before B15; either clone has identical hyperparameters.
    write_json(OUT/'augmented_selection.json',{'created_kst':timestamp(),'selection_metric':'validation_mae','winner':winner.to_dict(),'registry':transfer,'test_evaluated':False,'protocol':'Compare all four tuned A13 model families on A13 and B15, with unchanged hyperparameters and identical train/validation tracks. Select minimum validation MAE; freeze the winning family/config for all ablations.'})
    write_json(OUT/'model_registry.json',registry)
    fixed_ablation(dataset,'augmented15')


def cluster_bootstrap(preds, columns, n_boot=2000):
    """Artist-cluster percentile intervals; rows of one artist travel together."""
    rng=np.random.default_rng(SEED); groups=preds.artist_id.unique(); idx=[np.flatnonzero(preds.artist_id.to_numpy()==g) for g in groups]
    arr={c:[] for c in columns}
    pairs=[(c,'A13') for c in columns if c!='A13'] if 'A13' in columns else []
    if 'B15' in columns:
        pairs += [(c,'B15') for c in ['C14_without_onset','D_onset_only'] if c in columns]
    if 'MLP' in columns and 'XGBoost' in columns:pairs.append(('XGBoost','MLP'))
    mae_delta={f'{c} minus {b}':[] for c,b in pairs}
    y=preds.danceability.to_numpy()
    for _ in range(n_boot):
        pick=np.concatenate([idx[j] for j in rng.integers(0,len(idx),len(idx))]); yy=y[pick]
        for c in columns:
            pp=preds[c].to_numpy()[pick];arr[c].append((np.abs(pp-yy).mean(),np.sqrt(np.square(pp-yy).mean()),1-np.square(pp-yy).sum()/np.square(yy-yy.mean()).sum()))
        for c,b in pairs:mae_delta[f'{c} minus {b}'].append(arr[c][-1][0]-arr[b][-1][0])
    rows=[]
    for c,a in arr.items():
        a=np.array(a)
        for j,m in enumerate(['mae','rmse','r2']):
            lo,hi=np.quantile(a[:,j],[.025,.975]);rows.append({'model_or_condition':c,'metric':m,'estimate':scores(y,preds[c])[m],'ci_lower':lo,'ci_upper':hi,'n_boot':n_boot,'unit':'artist'})
    for c,b in pairs:
        a=mae_delta[f'{c} minus {b}'];lo,hi=np.quantile(a,[.025,.975]);rows.append({'model_or_condition':f'{c} minus {b}','metric':'mae_difference','estimate':float(np.abs(preds[c]-y).mean()-np.abs(preds[b]-y).mean()),'ci_lower':lo,'ci_upper':hi,'n_boot':n_boot,'unit':'artist'})
    return pd.DataFrame(rows)


def freeze():
    if (OUT/'test_evaluation.json').exists():raise RuntimeError('Test already evaluated; do not reselect/refreeze.')
    reg=json.loads((OUT/'model_registry.json').read_text())
    # If available, family was selected among four unchanged A13/B15 transfers.
    # The final feature set is restricted to A13 or B15; ablations are ineligible.
    eligible=[r for r in reg if r.get('experiment')=='augmented15' and r['condition'] in ['A13','B15']]
    if not eligible:eligible=[r for r in reg if r.get('experiment')=='original13' and r['condition']=='A13']
    winner=min(eligible,key=lambda r:r['validation_mae'])
    manifest={'frozen_kst':timestamp(),'selection_metric':'validation_mae','test_evaluated_at_freeze':False,'test_policy':'one evaluation of all frozen family finalists and ablations; no changes based on test','training_policy':'retain train-only models for apples-to-apples validation/test comparison; no train+validation refit','winner':winner,'registry':reg,'model_sha256':{r['path']:sha(ROOT/r['path']) for r in reg},'dataset_sha256':{r['dataset']:sha(ROOT/r['dataset']) for r in reg},'code_sha256':sha(__file__),'seed':SEED,'bootstrap_repeats':2000,'bootstrap_unit':'artist','versions':versions()}
    write_json(OUT/'frozen_experiment.json',manifest)
    joblib.dump(joblib.load(ROOT/winner['path']),MODELS/'final_selected_model.joblib',compress=3)
    print('FROZEN',winner,flush=True)


def final_test():
    f=OUT/'frozen_experiment.json'
    if not f.exists():raise RuntimeError('Run freeze after all experimental conditions have been finalized.')
    if (OUT/'test_evaluation.json').exists():raise RuntimeError('Test results already exist; no repeated test evaluation allowed in the same run.')
    frozen=json.loads(f.read_text());reg=frozen['registry']
    assert sha(__file__)==frozen['code_sha256'], 'Modeling code changed after freeze.'
    for path,digest in frozen['model_sha256'].items():assert sha(ROOT/path)==digest
    for path,digest in frozen['dataset_sha256'].items():assert sha(ROOT/path)==digest
    rows=[];prediction_tables={}
    for r in reg:
        b=joblib.load(ROOT/r['path']);d=load_data(ROOT/r['dataset']);te=d[d.split=='test'];pred=b['model'].predict(te[b['features']])
        rows.append({'id':r['id'],'model':r['family'],'condition':r['condition'],'experiment':r.get('experiment','baseline'),'n_features':len(b['features']),'n_test':len(te),**scores(te.danceability,pred)})
        group=r.get('experiment','baseline')
        if group=='family_transfer15':group='transfer15_'+r['family'].lower().replace(' ','_')
        if group not in prediction_tables:prediction_tables[group]=te[['track_id','artist_id','genre_top','danceability']].copy()
        prediction_tables[group][r['family'] if group=='baseline' else r['condition']]=pred
    pd.DataFrame(rows).to_csv(OUT/'test_metrics.csv',index=False)
    for k,p in prediction_tables.items():
        p.to_csv(OUT/f'{k}_test_predictions.csv',index=False)
        cols=p.columns.difference(['track_id','artist_id','genre_top','danceability'],sort=False).tolist()
        cluster_bootstrap(p,cols).to_csv(OUT/f'{k}_test_bootstrap.csv',index=False)
    selected=next(r for r in rows if r['id']==frozen['winner']['id'])
    winner=frozen['winner']; selected_predictions=prediction_tables[winner.get('experiment','baseline')]
    key=winner['condition'] if winner.get('experiment') else winner['family']
    residual=selected_predictions[key]-selected_predictions.danceability
    detail=selected_predictions[['track_id','artist_id','genre_top','danceability']].copy()
    detail['prediction']=selected_predictions[key];detail['error']=residual;detail['absolute_error']=np.abs(residual);detail['squared_error']=residual**2
    detail.to_csv(OUT/'selected_test_predictions.csv',index=False)
    genre=detail.groupby('genre_top',dropna=False).agg(n=('track_id','size'),mae=('absolute_error','mean'),mse=('squared_error','mean'),mean_error=('error','mean'))
    genre['rmse']=np.sqrt(genre.pop('mse'));genre.to_csv(OUT/'selected_test_genre_errors.csv')
    write_json(OUT/'test_evaluation.json',{'evaluated_kst':timestamp(),'frozen_manifest_sha256':sha(f),'selected_model_test':selected,'n_frozen_models_evaluated':len(rows),'no_post_test_tuning':True,'bootstrap_repeats':2000})
    print('FINAL SELECTED TEST',json.dumps(selected),flush=True)


def main():
    global OUT, MODELS
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['fit','augment','freeze','test']);ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--run-name',default='',help='Separate results/modeling_<name> and models/<name> for an independent rerun');ap.add_argument('--dataset',type=Path,default=ROOT/'data/processed/modeling_dataset_15.csv');a=ap.parse_args()
    if a.run_name:
        if not a.run_name.replace('_','').replace('-','').isalnum():raise ValueError('run-name must be letters, numbers, underscore or hyphen')
        OUT=ROOT/f'results/modeling_{a.run_name}';MODELS=ROOT/'models'/a.run_name
    if a.command=='fit':fit_baselines(a.jobs)
    elif a.command=='augment':augment(a.dataset)
    elif a.command=='freeze':freeze()
    else:final_test()
if __name__=='__main__':main()
