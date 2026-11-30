import argparse, hashlib, json, os, pathlib, subprocess, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import fft, signal
from numpy.lib.stride_tricks import sliding_window_view

ROOT=pathlib.Path(__file__).resolve().parent
SR=22050
N=2048
HOP=512
MIN_SEC=25
MAX_SEC=30
FEATURES=('tempo_bpm beat_regularity onset_density onset_strength_mean rms_mean rms_std '
          'low_band_power_ratio spectral_centroid_mean spectral_bandwidth_mean spectral_rolloff_mean '
          'zero_crossing_rate_mean spectral_flatness_mean mfcc2_mean').split()
F=np.fft.rfftfreq(N,1/SR)
WINDOW=signal.windows.hann(N,sym=False).astype('float32')
LOW=(F>=20)&(F<=200)
def hz_to_mel(x): return 2595*np.log10(1+x/700)
M=hz_to_mel(F)
BINS=np.linspace(0,M[-1],66)
MEL=np.maximum(0,np.minimum((M[None,:]-BINS[:-2,None])/(BINS[1:-1,None]-BINS[:-2,None]),
                 (BINS[2:,None]-M[None,:])/(BINS[2:,None]-BINS[1:-1,None]))).astype('float32')

def rhythmic_features(onset,duration):
    rate=SR/HOP
    peaks,_=signal.find_peaks(onset,distance=round(.12*rate),prominence=max(float(np.std(onset))*.5,1e-7))
    density=len(peaks)/duration
    if len(peaks)<4: return np.nan,np.nan,density
    v=onset-onset.mean()
    ac=signal.correlate(v,v,method='fft')[len(v)-1:]
    lo,hi=int(np.ceil(60*rate/200)),int(np.floor(60*rate/55))
    local,_=signal.find_peaks(ac)
    loc=local[(local>=lo)&(local<=hi)]
    if not len(loc) or ac[0]<=0: return np.nan,np.nan,density
    # Mild log-tempo prior near 120 BPM; low-evidence estimates remain missing.
    prior=np.exp(-.5*(np.log2((60*rate/loc)/120)/1.0)**2)
    lag=int(loc[np.argmax(ac[loc]*prior)])
    if ac[lag]/ac[0] < .08: return np.nan,np.nan,density
    offset=float(np.clip(.5*(ac[lag-1]-ac[lag+1])/(ac[lag-1]-2*ac[lag]+ac[lag+1]),-.5,.5))
    period=lag+offset
    # Dynamic programming on detected onsets: reward strength, penalize interval deviation.
    strength=onset[peaks]/max(float(np.max(onset[peaks])),1e-12)
    scores=strength.copy(); parent=np.full(len(peaks),-1)
    for j in range(1,len(peaks)):
        delta=peaks[j]-peaks[:j]
        ix=np.flatnonzero((delta>=.65*period)&(delta<=1.45*period))
        if len(ix):
            s=scores[ix]-2*np.log(delta[ix]/period)**2
            k=int(np.argmax(s))
            if s[k]>0:
                scores[j]+=s[k];parent[j]=ix[k]
    beats=[]
    k=int(np.argmax(scores))
    while k>=0:
        beats.append(peaks[k]);k=parent[k]
    gaps=np.diff(beats[::-1])/rate
    reg=1/(1+float(np.std(gaps)/np.mean(gaps))) if len(gaps)>=4 else np.nan
    return 60*rate/period,reg,density

def values(y):
    frames=sliding_window_view(y,N)[::HOP]
    rawpow=np.mean(frames**2,axis=1)
    if float(np.mean(rawpow))<1e-9: raise ValueError('silent_or_nearly_silent')
    rms=np.sqrt(rawpow)
    p=(np.abs(fft.rfft(frames*WINDOW,axis=1))**2).astype('float32')
    totals=p.sum(axis=1)
    good=totals>1e-12
    if not np.any(good): raise ValueError('no_active_spectral_frames')
    act=p[good]; total=totals[good]
    centroid=(act@F)/total
    variance=np.maximum((act@(F*F))/total-centroid**2,0)
    roll=F[np.argmax(np.cumsum(act,axis=1)>=.85*total[:,None],axis=1)]
    flat=np.exp(np.mean(np.log(np.maximum(act,1e-12)),axis=1))/np.maximum(np.mean(act,axis=1),1e-12)
    zcr=np.count_nonzero(np.signbit(frames[:,1:])!=np.signbit(frames[:,:-1]),axis=1)/(N-1)
    mel=p@MEL.T
    db=10*np.log10(np.maximum(mel,1e-12))
    mfcc=fft.dct(db,type=2,axis=1,norm='ortho')
    onset=np.r_[0.,np.maximum(np.diff(db,axis=0),0).mean(axis=1)]
    bpm,reg,density=rhythmic_features(onset,len(y)/SR)
    return [bpm,reg,density,float(onset.mean()),float(rms.mean()),float(rms.std()),
        float(act[:,LOW].sum(dtype=np.float64)/total.sum(dtype=np.float64)),float(centroid.mean()),
        float(np.sqrt(variance).mean()),float(roll.mean()),float(zcr.mean()),float(flat.mean()),
        float(mfcc[good,1].mean())]

def extract(path):
    tid=int(path.stem)
    try:
        proc=subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1','-i',str(path),'-map','0:a:0','-t',str(MAX_SEC),'-ac','1','-ar',str(SR),'-f','f32le','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=35,check=True)
        y=np.frombuffer(proc.stdout,dtype='<f4')
        if len(y)<MIN_SEC*SR: raise ValueError('short_clip')
        if not np.isfinite(y).all(): raise ValueError('nonfinite_pcm')
        x=values(y)
        if not np.isfinite(x[2:]).all(): raise ValueError('nonfinite_feature')
        return dict(track_id=tid,status='ok',duration_seconds=len(y)/SR,pcm_sha256=hashlib.sha256(proc.stdout).hexdigest(),**{k:float(v) if np.isfinite(v) else None for k,v in zip(FEATURES,x)})
    except (ValueError,subprocess.SubprocessError) as e:
        detail=getattr(e,'stderr',None)
        return dict(track_id=tid,status='excluded',reason=(type(e).__name__+': '+(detail.decode(errors='replace').strip()[:300] if detail else str(e))))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--watch',action='store_true')
    args=p.parse_args()
    log=ROOT/'extraction.jsonl'
    seen=set()
    if log.exists():
        with log.open() as f:
            seen={json.loads(l)['track_id'] for l in f if l.strip()}
    with ProcessPoolExecutor(args.workers) as pool,log.open('a',buffering=1) as f:
        while True:
            files=sorted(x for x in (ROOT/'audio').glob('*.mp3') if int(x.stem) not in seen)
            for row in pool.map(extract,files,chunksize=2):
                f.write(json.dumps(row,allow_nan=False)+'\n')
                seen.add(row['track_id'])
                if len(seen)%50==0: print('features processed',len(seen),flush=True)
            if not args.watch: break
            time.sleep(2)

if __name__=='__main__':main()
