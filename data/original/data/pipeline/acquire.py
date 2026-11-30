import argparse, io, zipfile, os, pathlib, re, subprocess, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np

BASE='https://os.unil.cloud.switch.ch/fma/'
ROOT=pathlib.Path(__file__).resolve().parent
def request(url, spec, attempts=3):
    for i in range(attempts):
        try:
            import tempfile
            with tempfile.TemporaryFile() as headers:
                q=subprocess.run(['curl','-fsS','--connect-timeout','10','--max-time','90','-D',f'/proc/self/fd/{headers.fileno()}','-r',spec,url],stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(headers.fileno(),))
                if q.returncode: raise OSError(q.stderr.decode(errors='replace').strip())
                headers.seek(0)
                m=re.findall(rb'(?im)^content-range: bytes (\d+)-(\d+)/(\d+)',headers.read())
                if not m: raise OSError('missing Content-Range')
                a,b,n=map(int,m[-1]); exp=(max(0,n-int(spec[1:])),n-1) if spec.startswith('-') else tuple(map(int,spec.split('-')))
                if (a,b)!=exp or len(q.stdout)!=b-a+1: raise OSError(f'wrong range {(a,b)} vs {exp}')
                return a,n,q.stdout
        except (OSError,ValueError) as e:
            last=e
            time.sleep(1+i)
    raise OSError(f'{spec}: {last}')

class RangeFile:
    def __init__(self,name,tail,size):
        self.url=BASE+name
        self.tail=tail; self.size=size; self.pos=0
    def seek(self,p,w=0):
        self.pos=(0,self.pos,self.size)[w]+p
        if self.pos<0: raise ValueError('negative seek')
        return self.pos
    def seekable(self): return True
    def tell(self): return self.pos
    def read(self,n=-1):
        start=self.pos
        end=self.size if n<0 else min(self.size,start+n)
        if start>=end: return b''
        t=self.size-len(self.tail)
        if start>=t:
            b=self.tail[start-t:end-t]
        else:
            _,_,b=request(self.url,f'{start}-{end-1}')
        self.pos=end
        return b

class MemberReader:
    def __init__(self,offset,data):
        self.offset=offset; self.file=io.BytesIO(data)
    def seek(self,n,w=0):
        return self.file.seek(n-self.offset if w==0 else n,w)+self.offset
    def tell(self): return self.file.tell()+self.offset
    def read(self,n=-1): return self.file.read(n)
    def seekable(self): return True

def archive(name,suffix):
    path=ROOT/suffix
    if path.is_file():
        n={'fma_medium.zip':23825005356,'fma_metadata.zip':358412441}[name]
        tail=path.read_bytes()
        if tail[:2]==b'PK' or tail[-256:].find(b'PK\x05\x06')>=0: return zipfile.ZipFile(RangeFile(name,tail,n))
    _,n,tail=request(BASE+name,'-4194304' if 'medium' in name else '-1048576')
    path.write_bytes(tail)
    return zipfile.ZipFile(RangeFile(name,tail,n))

def entry_bytes(z,info):
    if not isinstance(z.fp, RangeFile):
        return z.read(info)
    a=info.header_offset
    end=min(z.fp.size-1,a+info.compress_size+30+len(info.filename.encode())+1024-1)
    _,_,data=request(z.fp.url,f'{a}-{end}')
    reader=MemberReader(a,data)
    import copy
    zz=copy.copy(z)
    zz.fp=reader
    zz._lock=threading.RLock()
    zz._fileRefCnt=1
    with zz.open(info) as f:
        return f.read()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=20)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--metadata-only',action='store_true')
    p.add_argument('--local-metadata',type=pathlib.Path)
    p.add_argument('--local-medium',type=pathlib.Path)
    a=p.parse_args()
    (ROOT/'raw').mkdir(exist_ok=True)
    (ROOT/'audio').mkdir(exist_ok=True)
    zm=zipfile.ZipFile(a.local_metadata) if a.local_metadata else archive('fma_metadata.zip','meta_tail')
    za=zipfile.ZipFile(a.local_medium) if a.local_medium else archive('fma_medium.zip','medium_tail')
    infos={int(pathlib.PurePosixPath(i.filename).stem):i for i in za.infolist() if re.search(r'/\d+\.mp3$',i.filename)}
    print('medium MP3 files',len(infos),flush=True)
    def fetch_meta(name):
        f=ROOT/'raw'/name
        if not f.is_file():
            i=next(i for i in zm.infolist() if i.filename.endswith('/'+name))
            f.write_bytes(entry_bytes(zm,i))
        return f
    with ThreadPoolExecutor(2) as ex:
        ef,tf=list(ex.map(fetch_meta,['echonest.csv','tracks.csv']))
    e=pd.read_csv(ef,index_col=0,header=[0,1,2])
    t=pd.read_csv(tf,index_col=0,header=[0,1],low_memory=False)
    assert e.index.is_unique and t.index.is_unique
    labels=pd.to_numeric(e[('echonest','audio_features','danceability')],errors='coerce')
    allids=sorted(set(infos)&set(labels.index)&set(t.index))
    d=pd.DataFrame({'danceability':labels.reindex(allids),'artist_id':t[('artist','id')].reindex(allids),'genre_top':t[('track','genre_top')].reindex(allids),'license':t[('track','license')].reindex(allids),'fma_subset':t[('set','subset')].reindex(allids),'archive_member':[infos[i].filename for i in allids]})
    d.index.name='track_id'
    assert set(d.fma_subset.unique())<= {'small','medium'}
    status=np.select([~np.isfinite(d.danceability),~d.danceability.between(0,1),d.artist_id.isna()],['invalid_or_missing_target','target_out_of_range','missing_artist_id'],default='candidate')
    d['candidate_status']=status
    d.to_csv(ROOT/'raw'/'join_audit.csv')
    candidates=d.loc[d.candidate_status=='candidate'].copy()
    candidates.artist_id=candidates.artist_id.astype(int)
    candidates.to_csv(ROOT/'raw'/'candidates.csv')
    print('echo',len(e),'tracks',len(t),'joined',len(d),'statuses',d.candidate_status.value_counts().to_dict(),'subset',candidates.fma_subset.value_counts().to_dict(),flush=True)
    if a.metadata_only: return
    # Seeded order gives a representative partial dataset if the acquisition is interrupted.
    ids=candidates.sample(frac=1,random_state=42).index.tolist()
    ids=ids[a.start:a.start+a.limit if a.limit else None]
    def fetch_audio(i):
        f=ROOT/'audio'/f'{i:06d}.mp3'
        if f.is_file(): return i,'already'
        try:
            data=entry_bytes(za,infos[i])
            tmp=f.with_suffix(f'.{os.getpid()}.part')
            tmp.write_bytes(data);tmp.replace(f)
            return i,'downloaded'
        except (OSError,ValueError,zipfile.BadZipFile) as e:
            return i,f'error: {e}'
    with ThreadPoolExecutor(a.workers) as ex,(ROOT/'acquisition.log').open('a',buffering=1) as log:
        fs=[ex.submit(fetch_audio,i) for i in ids]
        for j,f in enumerate(as_completed(fs),1):
            i,s=f.result();log.write(f'{i}\t{s}\n')
            if j%50==0 or j==len(ids): print('acquisition complete',j,'/',len(ids),flush=True)

if __name__=='__main__': main()
