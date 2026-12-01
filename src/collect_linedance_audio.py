"""Download artist-offered research reference audio and extract matched 30s clips.

No Spotify/Apple/YouTube audio is downloaded. Full audio remains in an explicitly
chosen local cache, outside the distributable project. Artist-offered free download
does not imply Creative Commons or a grant to redistribute the audio.
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess,urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
from extract_features_15 import extract,FEATURES

ROOT=Path(__file__).resolve().parents[1]
REFERENCES=[dict(track_id='andreas_linden_show_it_off',song_title='Show It Off',artist='Andreas Linden',
 download_url='https://www.dropbox.com/s/59nkv56mu6x23i9/Andreas%20Linden%20-%20Show%20it%20off.mp3?dl=1',
 source_url='https://www.copperknob.co.uk/stepsheets/TS7KN8J/five-together',
 artist_confirmation_url='https://www.djandreaslinden.de/biografie/',
 dance_name='Five Together',choreography_date='2020-08',
 license='Artist-provided free download linked by choreographers and confirmed in artist biography; no general redistribution license found; audio not redistributed',
 sampling_reason='Availability of lawful original-song download and independently documented actual line-dance use; not selected on Danceability or acoustic feature value')]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cache',type=Path,default=ROOT.parent/'linedance_audio_cache');args=ap.parse_args()
 cache=args.cache;cache.mkdir(parents=True,exist_ok=True)
 clips=cache/'center30';clips.mkdir(exist_ok=True)
 center=ROOT/'data/processed/linedance_audio';first=ROOT/'data/processed/linedance_audio_first30'
 for p in [center,first]:p.mkdir(parents=True,exist_ok=True)
 metadata=[];records=[];first_records=[]
 for ref in REFERENCES:
  full=cache/(ref['track_id']+'.mp3');clip=clips/full.name
  rec=dict(ref);rec['processed_at_kst']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
  rec['source_verified_at_kst']='2026-11-17'
  rec['cohort']='independent_exploratory_acoustic_reference; not primary Spotify-score cohort'
  try:
   if not full.exists():full.write_bytes(urllib.request.urlopen(ref['download_url'],timeout=60).read())
   dur=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','default=noprint_wrappers=1:nokey=1',str(full)],text=True).strip())
   offset=max(0,int(dur)//2-15)
   cmd=['ffmpeg','-nostdin','-v','error','-y','-i',str(full),'-ss',str(offset),'-t','30','-acodec','copy',str(clip)]
   subprocess.run(cmd,check=True,capture_output=True,timeout=60)
   a=extract(clip);b=extract(full)
   records.append(a);first_records.append(b)
   rec.update(status=a['status'],full_duration_seconds=dur,excerpt_offset_seconds=offset,excerpt_selection='FMA creation.py: floor(duration_seconds)//2 - 15; ffmpeg stream-copy30s, then identical decoding22,050Hz/mono/first30s',full_audio_sha256=hashlib.sha256(full.read_bytes()).hexdigest(),excerpt_mp3_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),audio_bytes=full.stat().st_size,cache_relative_file=full.name,excerpt_relative_file='center30/'+full.name,external_danceability=None,external_score_status='not_available_in_primary_matched_Spotify_cohort',cut_command=['ffmpeg','-i','FULL_MP3','-ss',str(offset),'-t','30','-acodec','copy','EXCERPT_MP3'])
  except Exception as e:rec.update(status='failed',error=str(e))
  rec.update(reference_id=ref['track_id'],license_note=rec['license'],clip_start_seconds=rec.get('excerpt_offset_seconds'),clip_duration_seconds=30,mp3_sha256=rec.get('full_audio_sha256'),source_path=str(full),privateaudio_path=str(full))
  metadata.append(rec)
 for path,rows in [(center,records),(first,first_records)]:
  if not rows:continue
  d=pd.DataFrame(rows)
  d.to_csv(path/'feature_extraction_audit.csv',index=False)
  d.loc[d.status.eq('ok'),['track_id',*FEATURES]].to_csv(path/'all_audio_features_15.csv',index=False,float_format='%.10g')
  (path/'feature_extraction.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
 pd.DataFrame(metadata).to_csv(ROOT/'data/external/linedance_audio_manifest.csv',index=False)
 (ROOT/'data/external/linedance_audio_manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
 print(json.dumps(metadata,ensure_ascii=False))

if __name__=='__main__':main()
