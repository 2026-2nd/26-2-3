"""Descriptive plots for the training partition only; no model training."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    folder=args.directory
    d=pd.read_csv(folder/'modeling_dataset.csv').merge(pd.read_csv(folder/'splits.csv'),validate='one_to_one')
    tr=d.loc[d.split=='train'].copy()
    bpm=tr.dropna(subset=['tempo_bpm']).sort_values('tempo_bpm').reset_index(drop=True)
    pair=None
    for i,r in bpm.iterrows():
        end=bpm.tempo_bpm.searchsorted(r.tempo_bpm+1.5,side='right')
        if end<=i+1: continue
        w=bpm.iloc[i+1:end]
        t=(w.danceability-r.danceability).abs().idxmax()
        gap=abs(bpm.at[t,'danceability']-r.danceability)
        if pair is None or gap>pair[0]: pair=(gap,i,t)
    summary={'train_rows':len(tr),'train_target':tr.danceability.describe().to_dict(),'train_nonmissing_bpm':len(bpm),'train_bpm_target_spearman':float(bpm[['tempo_bpm','danceability']].corr(method='spearman').iloc[0,1])}
    if pair:
        summary['illustrative_pair']=bpm.loc[[pair[1],pair[2]],['track_id','tempo_bpm','danceability']].to_dict(orient='records')
    (folder/'train_profile.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    fig.suptitle(f'FMA Danceability | Training partition only (n = {len(tr):,})',fontsize=13,fontweight='bold')
    ax[0].hist(tr.danceability,bins=np.linspace(0,1,21),color='#28597c',edgecolor='white')
    ax[0].set(title='Echo Nest score distribution',xlabel='Danceability label',ylabel='Tracks',xlim=(0,1))
    ax[1].scatter(bpm.tempo_bpm,bpm.danceability,s=8,alpha=.23,color='#28597c',edgecolors='none')
    ax[1].set(title=f'Estimated tempo vs. label (n = {len(bpm):,})',xlabel='Estimated tempo (BPM)',ylabel='Danceability label',xlim=(53,202),ylim=(0,1))
    if pair:
        ix=[pair[1],pair[2]]
        ax[1].scatter(bpm.loc[ix,'tempo_bpm'],bpm.loc[ix,'danceability'],s=42,c='#c4512e',zorder=4,label='Illustrative pair')
        ax[1].legend(loc='lower right',frameon=False)
    for a in ax:
        a.spines[['right','top']].set_visible(False)
        a.grid(axis='y',color='#e5e9ed',linewidth=.6)
        a.set_axisbelow(True)
    fig.savefig(folder/'train_profile.png',dpi=180,facecolor='white')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__': main()
