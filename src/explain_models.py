"""Interpret fitted validation models and produce figures from measured data.

Interpretation is descriptive, not causal. Correlations use training observations.
Feature selection is not based on test data. Run after modeling.py fit / augment;
rerun after modeling.py test only to render already-frozen final test results.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import joblib,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor,DMatrix
import shap
from modeling import ROOT,OUT,BASE,MODELS,FEATURES,SEED,load_data,scores,write_json,cluster_bootstrap,evaluate_fit

FIG=ROOT/'figures'
plt.rcParams.update({'figure.dpi':130,'savefig.dpi':180,'font.size':10,'axes.titlesize':13,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'font.family':'DejaVu Sans'})
COLORS={'train':'#365e85','validation':'#df8051','test':'#58866b'}
LABELS={'A13':'A: original 13','B15':'B: all 15','C14_without_onset':'C: 14 without onset','D_onset_only':'D: onset only','E_BPM_only':'E: BPM only','A12_without_onset':'12 without onset','A14_plus_percussive':'13 + percussive','A14_plus_beat_clarity':'13 + beat clarity'}
SHORT={'tempo_bpm':'Tempo','beat_regularity':'Beat regularity','onset_density':'Onset density','onset_strength_mean':'Onset strength','rms_mean':'RMS mean','rms_std':'RMS SD','low_band_power_ratio':'Low-band ratio','spectral_centroid_mean':'Spectral centroid','spectral_bandwidth_mean':'Spectral bandwidth','spectral_rolloff_mean':'Spectral rolloff','zero_crossing_rate_mean':'Zero crossings','spectral_flatness_mean':'Spectral flatness','mfcc2_mean':'MFCC 2','percussive_energy_ratio':'Percussive ratio','beat_clarity':'Beat clarity'}

def finish(fig,name):
    fig.savefig(FIG/name,bbox_inches='tight');plt.close(fig)

def artist_delta_ci(pred,base,others,n=2000):
    rng=np.random.default_rng(SEED); grouped=pred.groupby('artist_id',sort=True);groups=list(grouped.groups)
    sizes=grouped.size().to_numpy(); y=pred.danceability.to_numpy(); base_err=np.abs(pred[base].to_numpy()-y)
    weight=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=n)
    denom=weight@sizes
    rows=[]
    for c in others:
        diff=np.abs(pred[c].to_numpy()-y)-base_err
        sums=pd.Series(diff,index=pred.index).groupby(pred.artist_id).sum().to_numpy()
        boot=(weight@sums)/denom;lo,hi=np.quantile(boot,[.025,.975])
        rows.append({'condition':c,'reference':base,'mae_difference':float(diff.mean()),'ci_lower':float(lo),'ci_upper':float(hi),'bootstrap_repeats':n,'unit':'artist','interpretation':'exploratory unadjusted paired percentile interval'})
    return pd.DataFrame(rows)

def explanations(kind,loo=True):
    registry=json.loads((OUT/'model_registry.json').read_text()); candidates=[r for r in registry if r.get('experiment')==kind and r['condition'] in ['A13','B15']]
    entry=next((r for r in candidates if kind=='augmented15' and r['condition']=='B15'),min(candidates,key=lambda r:r['validation_mae'])); bundle=joblib.load(ROOT/entry['path']);model=bundle['model'];cols=bundle['features'];d=load_data(ROOT/entry['dataset']);tr=d[d.split=='train'];va=d[d.split=='validation']
    if kind=='original13':
        bp=pd.read_csv(OUT/'validation_predictions.csv')
        artist_delta_ci(bp,entry['family'],[c for c in bp.columns[4:] if c!=entry['family']]).to_csv(OUT/'baseline_validation_paired_bootstrap.csv',index=False)
    cache=OUT/f'{kind}_interpretation.json'
    if cache.exists():
        old=json.loads(cache.read_text())
        if old['id']==entry['id'] and (OUT/f'{kind}_permutation_importance.csv').exists():
            print('Reuse interpretation',kind,flush=True);return entry
    imp=permutation_importance(model,va[cols],va.danceability,scoring='neg_mean_absolute_error',n_repeats=30,random_state=SEED,n_jobs=1)
    pi=pd.DataFrame({'feature':cols,'mae_increase_mean':imp.importances_mean,'mae_increase_std':imp.importances_std,'repeat_q025':np.quantile(imp.importances,.025,axis=1),'repeat_q975':np.quantile(imp.importances,.975,axis=1)})
    pi.sort_values('mae_increase_mean',ascending=False).to_csv(OUT/f'{kind}_permutation_importance.csv',index=False)
    corr=tr[cols+['danceability']].corr(method='spearman');corr.to_csv(OUT/f'{kind}_train_spearman.csv')
    # Approximate interventional Shapley values for the selected estimator.
    # Background observations come from train; evaluated observations from validation.
    rng=np.random.default_rng(SEED);bi=np.sort(rng.choice(len(tr),min(32,len(tr)),replace=False));vi=np.sort(rng.choice(len(va),min(256,len(va)),replace=False))
    transform=model[:-1];estimator=model[-1]
    background=transform.transform(tr.iloc[bi][cols]);x=transform.transform(va.iloc[vi][cols])
    start=time.perf_counter()
    if isinstance(estimator,(XGBRegressor,RandomForestRegressor)):
        explainer=shap.TreeExplainer(estimator,data=background,feature_perturbation='interventional',model_output='raw')
        values=explainer(x,check_additivity=True)
        method='exact TreeSHAP interventional with 32 training background rows'
    else:
        explainer=shap.Explainer(estimator.predict,shap.maskers.Independent(background,max_samples=len(background)),algorithm='permutation',feature_names=cols,seed=SEED)
        values=explainer(x,max_evals=16*(2*len(cols)+1),batch_size=2048,silent=True)
        method='permutation SHAP approximation: 16 forward/reverse cycles, 32 training background rows'
    raw=values.values;bp=np.asarray(values.base_values);p=estimator.predict(x)
    max_error=float(np.max(np.abs(raw.sum(axis=1)+bp-p)))
    assert max_error<1e-4
    frame=pd.DataFrame(raw,columns=cols);frame.insert(0,'track_id',va.iloc[vi].track_id.to_numpy());frame['base_value']=bp;frame['prediction']=p;frame.to_csv(OUT/f'{kind}_shap_values.csv',index=False)
    pd.DataFrame({'feature':cols,'mean_absolute_shap':np.abs(raw).mean(axis=0)}).sort_values('mean_absolute_shap',ascending=False).to_csv(OUT/f'{kind}_shap_importance.csv',index=False)
    imputed=model[0].transform(va.iloc[vi][cols]);np.savez_compressed(OUT/f'{kind}_shap_plot_data.npz',values=raw,data=imputed,features=np.array(cols))
    # Built-in split gain is available for XGBoost, not MLP. Report it honestly.
    xgb=next((r for r in registry if kind=='augmented15' and r['id']=='transfer15_xgboost_B15'),next(r for r in registry if r['id']=='baseline_xgboost'));xb=joblib.load(ROOT/xgb['path']);xm=xb['model'][-1]
    gain=xm.feature_importances_
    pd.DataFrame({'feature':xb['features'],'normalized_gain':gain,'model':'XGBoost '+xgb['condition']}).sort_values('normalized_gain',ascending=False).to_csv(OUT/f'{kind}_xgboost_intrinsic_importance.csv',index=False)
    # Exact path-dependent TreeSHAP for the XGBoost baseline provides a transparent cross-model check.
    tx=xb['model'][:-1].transform(va[xb['features']]);contrib=xm.get_booster().predict(DMatrix(tx),pred_contribs=True,approx_contribs=False)
    tc=pd.DataFrame(contrib[:,:-1],columns=xb['features']);tc.insert(0,'track_id',va.track_id.to_numpy());tc['base_value']=contrib[:,-1];tc.to_csv(OUT/f'{kind}_xgboost_exact_treeshap.csv',index=False)
    assert np.max(np.abs(contrib.sum(axis=1)-xm.predict(tx)))<1e-4
    if loo:
        ps=va[['track_id','artist_id','genre_top','danceability']].copy();ps['full']=model.predict(va[cols]);rows=[]
        for c in cols:
            sub=[f for f in cols if f!=c];mm=clone(model);row,pred=evaluate_fit(mm,sub,tr,va,entry['family'],bundle['selection']['config'],removed_feature=c)
            rows.append(row);ps[c]=pred
        pd.DataFrame(rows).to_csv(OUT/f'{kind}_leave_one_out.csv',index=False)
        ps.to_csv(OUT/f'{kind}_leave_one_out_predictions.csv',index=False)
        artist_delta_ci(ps,'full',cols).rename(columns={'condition':'removed_feature'}).to_csv(OUT/f'{kind}_leave_one_out_bootstrap.csv',index=False)
    preds=pd.read_csv(OUT/f'{kind}_validation_predictions.csv');conditions=list(preds.columns[4:]);paired=artist_delta_ci(preds,'A13',[c for c in conditions if c!='A13'])
    if 'B15' in conditions:paired=pd.concat([paired,artist_delta_ci(preds,'B15',[c for c in ['C14_without_onset','D_onset_only'] if c in conditions])],ignore_index=True)
    paired.to_csv(OUT/f'{kind}_validation_paired_bootstrap.csv',index=False)
    write_json(cache,{'id':entry['id'],'family':entry['family'],'features':cols,'split':'validation','permutation_repeats':30,'permutation_sd_is_not_sample_ci':True,'shap_method':method,'shap_background_track_ids':tr.iloc[bi].track_id.tolist(),'shap_evaluated_track_ids':va.iloc[vi].track_id.tolist(),'shap_max_additivity_error':max_error,'interpretation_elapsed_seconds_from_shap_start_including_loo':time.perf_counter()-start,'causal_interpretation':False,'leave_one_out_retraining':loo})
    return entry


def selected_model_shap():
    """Canonical SHAP salience for the exact A13/B15 model eligible for freeze.

    The recommendation code must not infer model identity from feature count.
    This export is computed on validation with a training-only background.
    """
    registry=json.loads((OUT/'model_registry.json').read_text())
    candidates=[r for r in registry if r.get('experiment')=='augmented15' and r['condition'] in ['A13','B15']]
    if not candidates:candidates=[r for r in registry if r.get('experiment')=='original13' and r['condition']=='A13']
    entry=min(candidates,key=lambda r:r['validation_mae']);b=joblib.load(ROOT/entry['path']);cols=b['features'];d=load_data(ROOT/entry['dataset']);tr=d[d.split.eq('train')];va=d[d.split.eq('validation')]
    transfer_predictions=OUT/'family_transfer15_validation_predictions.csv'
    if transfer_predictions.exists():
        fp=pd.read_csv(transfer_predictions);reference=entry['family']+' '+entry['condition']
        artist_delta_ci(fp,reference,[c for c in fp.columns[4:] if c!=reference]).to_csv(OUT/'family_transfer15_validation_paired_bootstrap.csv',index=False)
    rng=np.random.default_rng(SEED);bi=np.sort(rng.choice(len(tr),min(32,len(tr)),replace=False));vi=np.sort(rng.choice(len(va),min(256,len(va)),replace=False))
    pipeline=b['model'];estimator=pipeline[-1];background=pipeline[:-1].transform(tr.iloc[bi][cols]);x=pipeline[:-1].transform(va.iloc[vi][cols])
    if isinstance(estimator,(XGBRegressor,RandomForestRegressor)):
        values=shap.TreeExplainer(estimator,data=background,feature_perturbation='interventional',model_output='raw')(x,check_additivity=True)
        method='exact TreeSHAP interventional; 32 training background rows'
    else:
        exp=shap.Explainer(estimator.predict,shap.maskers.Independent(background,max_samples=len(background)),algorithm='permutation',feature_names=cols,seed=SEED)
        values=exp(x,max_evals=16*(2*len(cols)+1),batch_size=2048,silent=True)
        method='permutation SHAP approximation;16 forward/reverse cycles;32 training background rows'
    pred=estimator.predict(x);error=float(np.max(np.abs(values.values.sum(axis=1)+values.base_values-pred)));assert error<1e-4
    pd.DataFrame({'feature':cols,'mean_absolute_shap':np.abs(values.values).mean(axis=0)}).sort_values('mean_absolute_shap',ascending=False).to_csv(OUT/'selected_model_shap_importance.csv',index=False)
    frame=pd.DataFrame(values.values,columns=cols);frame.insert(0,'track_id',va.iloc[vi].track_id.to_numpy());frame['base_value']=values.base_values;frame['prediction']=pred;frame.to_csv(OUT/'selected_model_shap_values.csv',index=False)
    write_json(OUT/'selected_model_shap_meta.json',{'id':entry['id'],'family':entry['family'],'condition':entry['condition'],'features':cols,'model_artifact':entry['path'],'method':method,'background_split':'train','explanation_split':'validation','seed':SEED,'max_additivity_error':error,'background_track_ids':tr.iloc[bi].track_id.tolist(),'explanation_track_ids':va.iloc[vi].track_id.tolist(),'causal_interpretation':False})
    FIG.mkdir(parents=True,exist_ok=True)
    shap.summary_plot(values.values,pipeline[0].transform(va.iloc[vi][cols]),feature_names=[SHORT.get(f,f) for f in cols],max_display=len(cols),show=False,plot_size=(9,7),rng=np.random.default_rng(SEED))
    plt.title(f'Selected {entry["family"]} {entry["condition"]}: validation SHAP');plt.xlabel('SHAP contribution to predicted Danceability');plt.gcf().savefig(FIG/'model_selected_shap_summary.png',bbox_inches='tight',dpi=180);plt.close()
    print('Selected-model SHAP exported',entry['id'],flush=True)


def learning_curve():
    path=OUT/'learning_curve.csv'
    if path.exists():return
    sel=json.loads((OUT/'baseline_selection.json').read_text());winning=next(r for r in sel['registry'] if r['family']==sel['winner']['model']);b=joblib.load(ROOT/winning['path']);d=load_data();tr=d[d.split=='train'];va=d[d.split=='validation'];groups=tr.artist_id.unique();rng=np.random.default_rng(SEED);groups=rng.permutation(groups);rows=[]
    for frac in [.25,.5,.75,1.0]:
        sub=tr[tr.artist_id.isin(groups[:max(1,round(len(groups)*frac))])]
        model=clone(b['model']);row,_=evaluate_fit(model,b['features'],sub,va,winning['family'],b['selection']['config'],artist_fraction=frac,n_artists=sub.artist_id.nunique());rows.append(row)
    pd.DataFrame(rows).to_csv(path,index=False)


def plot_all(entry):
    FIG.mkdir(parents=True,exist_ok=True);kind=entry['experiment'];cols=entry['features'];done=(OUT/'test_evaluation.json').exists();d=load_data(ROOT/entry['dataset']);tr=d[d.split=='train']
    if done:
        dist=load_data();label=f'FMA modeling set (n={len(dist):,})'
    else:
        dist=load_data();dist=dist[dist.split=='train'];label=f'FMA training set (n={len(dist):,})'
    fig,ax=plt.subplots(figsize=(7.5,4.7),layout='constrained');ax.hist(dist.danceability,bins=np.linspace(0,1,31),color='#365e85',edgecolor='white');ax.axvline(dist.danceability.median(),color='#df8051',ls='--',label=f'Median {dist.danceability.median():.3f}');ax.set(xlabel='Echo Nest Danceability',ylabel='Track count',title=label,xlim=(0,1));ax.legend(frameon=False);finish(fig,'01_fma_danceability.png')
    comp=pd.read_csv(OUT/'validation_comparison.csv').sort_values('validation_mae');fig,ax=plt.subplots(1,3,figsize=(13.5,4.7),layout='constrained')
    for a,m,title in zip(ax,['mae','rmse','r2'],['MAE (lower is better)','RMSE (lower is better)','R² (higher is better)']):
        a.barh(comp.model,comp['validation_'+m],color=['#df8051' if x==entry['family'] else '#365e85' for x in comp.model]);a.invert_yaxis();a.set_title(title);a.set_xlabel('Validation');a.grid(axis='x',alpha=.18)
        for i,v in enumerate(comp['validation_'+m]):a.text(max(0,v)+.003,i,f'{v:.3f}',va='center',fontsize=9)
        a.margins(x=.2)
    fig.suptitle('All family finalists selected by validation MAE',fontsize=14);finish(fig,'02_model_comparison.png')
    predictions=pd.read_csv(OUT/f'{kind}_{"test" if done else "validation"}_predictions.csv');key=entry['condition'];predkey=json.loads((OUT/'frozen_experiment.json').read_text())['winner']['condition'] if done else key
    if predkey not in predictions:predkey=key
    pred=predictions[predkey];y=predictions.danceability;sc=scores(y,pred)
    fig,ax=plt.subplots(figsize=(6.2,5.4),layout='constrained');ax.scatter(y,pred,s=14,alpha=.35,color='#365e85',edgecolors='none');ax.plot([0,1],[0,1],ls='--',color='#df8051');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Observed Echo Nest Danceability',ylabel='Predicted Danceability',title=f'{entry["family"]} {predkey}: {"test" if done else "validation"} (n={len(y)})');ax.text(.04,.95,f'MAE {sc["mae"]:.3f}  RMSE {sc["rmse"]:.3f}  R² {sc["r2"]:.3f}',transform=ax.transAxes,va='top');finish(fig,'03_observed_predicted.png')
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained');xx=np.arange(len(comp));w=.35
    for a,m in zip(ax,['mae','r2']):
        a.bar(xx-w/2,comp['train_'+m],w,label='Train',color=COLORS['train']);a.bar(xx+w/2,comp['validation_'+m],w,label='Validation',color=COLORS['validation']);a.set_xticks(xx,comp.model,rotation=30,ha='right');a.set_ylabel(m.upper() if m!='r2' else 'R²');a.legend(frameon=False);a.grid(axis='y',alpha=.18)
    fig.suptitle('Train and validation: identical fitted models');finish(fig,'04_train_validation.png')
    c=pd.read_csv(OUT/f'{kind}_train_spearman.csv',index_col=0);labels=[SHORT.get(f,f) for f in c.columns];fig,ax=plt.subplots(figsize=(11.5,10),layout='constrained');im=ax.imshow(c,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_xticks(np.arange(len(c)),labels,rotation=55,ha='right');ax.set_yticks(np.arange(len(c)),labels);ax.set_title('Spearman correlations: training data only');fig.colorbar(im,ax=ax,shrink=.78,label='Spearman ρ');finish(fig,'05_feature_correlations.png')
    pi=pd.read_csv(OUT/f'{kind}_permutation_importance.csv').sort_values('mae_increase_mean');gainpath=OUT/f'{kind}_xgboost_intrinsic_importance.csv';gain=pd.read_csv(gainpath if gainpath.exists() else OUT/'xgboost_intrinsic_importance.csv').sort_values('normalized_gain');fig,ax=plt.subplots(1,2,figsize=(13.2,6.8),layout='constrained')
    ax[0].barh([SHORT.get(f,f) for f in gain.feature],gain.normalized_gain,color='#365e85');ax[0].set_title(str(gain.model.iloc[0])+': split gain');ax[0].set_xlabel('Normalized gain')
    ax[1].barh([SHORT.get(f,f) for f in pi.feature],pi.mae_increase_mean,xerr=pi.mae_increase_std,color='#df8051',error_kw={'linewidth':1});ax[1].axvline(0,color='gray',lw=.8);ax[1].set_title(f'{entry["family"]} {key}: permutation importance');ax[1].set_xlabel('Validation MAE increase (± permutation SD)');finish(fig,'06_feature_importance.png')
    zz=np.load(OUT/f'{kind}_shap_plot_data.npz');names=zz['features'].tolist();shap.summary_plot(zz['values'],zz['data'],feature_names=[SHORT.get(f,f) for f in names],max_display=len(names),show=False,plot_size=(9,6.8),rng=np.random.default_rng(SEED));plt.title(f'{entry["family"]} {key}: validation SHAP (n={len(zz["values"])})');plt.xlabel('SHAP contribution to predicted Danceability');plt.gcf().savefig(FIG/'07_shap_summary.png',bbox_inches='tight',dpi=180);plt.close()
    abl=pd.read_csv(OUT/f'{kind}_validation_ablation.csv');selected=[c for c in ['A13','B15','C14_without_onset','A12_without_onset','D_onset_only','E_BPM_only'] if c in set(abl.condition)];z=abl.set_index('condition').loc[selected];fig,ax=plt.subplots(1,2,figsize=(11.7,5),layout='constrained')
    for a,m in zip(ax,['mae','r2']):
        a.barh([LABELS[c] for c in selected],z['validation_'+m],color=['#df8051' if c.startswith('C14') or c.startswith('A12') else '#365e85' for c in selected]);a.invert_yaxis();a.set_xlabel('Validation '+('MAE' if m=='mae' else 'R²'));a.margins(x=.22)
        for i,v in enumerate(z['validation_'+m]):a.text(max(0,v)+.004,i,f'{v:.3f}',va='center')
    fig.suptitle(f'{entry["family"]}: fixed settings, identical comparison tracks');finish(fig,'08_onset_ablation.png')
    if 'B15' in set(abl.condition):
        z=abl.set_index('condition').loc[['A13','A14_plus_percussive','A14_plus_beat_clarity','B15']];fig,ax=plt.subplots(1,3,figsize=(12,5),layout='constrained')
        for a,m in zip(ax,['mae','rmse','r2']):
            a.bar(np.arange(len(z)),z['validation_'+m],color=['#365e85','#7c9bb6','#84a994','#df8051']);a.set_xticks(range(len(z)),[LABELS[c] for c in z.index],rotation=30,ha='right');a.set_title(m.upper() if m!='r2' else 'R²');a.set_ylabel('Validation');a.grid(axis='y',alpha=.2)
        fig.suptitle('Added features: identical tracks and fixed model settings');finish(fig,'09_features_13_vs_15.png')
        transfer=pd.read_csv(OUT/'family_transfer15_validation_comparison.csv').sort_values(['model','condition']);fig,axes=plt.subplots(1,3,figsize=(14.7,5.9),layout='constrained')
        labels=transfer.model+' '+transfer.condition
        for ax,m in zip(axes,['mae','rmse','r2']):
            ax.barh(labels,transfer['validation_'+m],color=['#365e85' if x=='A13' else '#df8051' for x in transfer.condition]);ax.invert_yaxis();ax.set_xlabel('Validation '+('R²' if m=='r2' else m.upper()));ax.margins(x=.15)
        fig.suptitle('A13 vs B15 across all tuned families: unchanged hyperparameters');finish(fig,'model_family_transfer_15.png')
    if done:
        tm=pd.read_csv(OUT/'test_metrics.csv');tm=tm.loc[tm.experiment.eq('baseline')].sort_values('mae');fig,axes=plt.subplots(1,3,figsize=(13.5,4.9),layout='constrained')
        for ax,m in zip(axes,['mae','rmse','r2']):
            ax.barh(tm.model,tm[m],color='#58866b');ax.invert_yaxis();ax.set_xlabel('Test '+('R²' if m=='r2' else m.upper()));ax.margins(x=.2)
            for i,v in enumerate(tm[m]):ax.text(max(0,v)+.003,i,f'{v:.3f}',va='center')
        fig.suptitle('Frozen A13 family finalists: held-out test');finish(fig,'model_test_comparison.png')
    lc=pd.read_csv(OUT/'learning_curve.csv');fig,ax=plt.subplots(figsize=(7.5,4.7),layout='constrained')
    for split in ['train','validation']:ax.plot(lc.n_train,lc[split+'_mae'],marker='o',label=split.title(),color=COLORS[split])
    ax.set(xlabel='Training tracks (whole artist groups)',ylabel='MAE',title=f'{lc.model.iloc[0]} A13: fixed-setting learning curve');ax.legend(frameon=False);finish(fig,'model_learning_curve.png')
    loo=OUT/f'{kind}_leave_one_out_bootstrap.csv'
    if loo.exists():
        z=pd.read_csv(loo).sort_values('mae_difference');fig,ax=plt.subplots(figsize=(9,6.7),layout='constrained');y=np.arange(len(z));ax.scatter(z.mae_difference,y,color='#365e85',zorder=3)
        for i,(_,r) in enumerate(z.iterrows()):ax.plot([r.ci_lower,r.ci_upper],[i,i],color='#365e85',lw=1.5)
        ax.axvline(0,color='#df8051',ls='--');ax.set_yticks(y,[SHORT.get(f,f) for f in z.removed_feature]);ax.set_xlabel('Validation MAE difference after feature removal');ax.set_title('Leave-one-out retraining: artist bootstrap 95% intervals');finish(fig,'model_leave_one_out.png')


def main():
    global OUT, MODELS, FIG
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['original13','augmented15'],default='original13');ap.add_argument('--skip-loo',action='store_true');ap.add_argument('--run-name',default='');ap.add_argument('--plots-only',action='store_true');a=ap.parse_args()
    if a.run_name:
        if not a.run_name.replace('_','').replace('-','').isalnum():raise ValueError('Invalid run name')
        OUT=ROOT/f'results/modeling_{a.run_name}';MODELS=ROOT/'models'/a.run_name;FIG=ROOT/'figures'/a.run_name
    if a.plots_only:
        reg=json.loads((OUT/'model_registry.json').read_text());candidates=[r for r in reg if r.get('experiment')==a.kind and r['condition'] in ['A13','B15']];entry=next((r for r in candidates if a.kind=='augmented15' and r['condition']=='B15'),min(candidates,key=lambda r:r['validation_mae']))
    else:entry=explanations(a.kind,not a.skip_loo);learning_curve();selected_model_shap()
    plot_all(entry)
if __name__=='__main__':main()
