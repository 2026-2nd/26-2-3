"""Conservative, auditable linkage to the public Spotify Web API snapshot.

Scores never influence title/artist selection. Main cohort accepts an exact linked
playlist Spotify ID, or a unique ID for normalized title and compatible artist
credits. Alternative versions (live/remix/remaster/clean) are never stripped.
Multiple releases are excluded from main; an explicitly separate sensitivity
cohort adds groups whose entire numeric audio-feature signature and duration agree.
"""
from __future__ import annotations
import argparse,hashlib,json,re,urllib.request
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
from lxml import html
from collect_linedance import norm,SOURCES

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data'/'external'
SCORE_URL='https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset'
NUMERIC=['duration_ms','explicit','danceability','energy','key','loudness','mode','speechiness','acousticness','instrumentalness','liveness','valence','tempo','time_signature']

def artist_ok(raw,candidate):
 parts=[norm(x) for x in str(candidate).split(';')]
 if not norm(raw) or any(not x for x in parts):return False
 if norm(raw) in parts or norm(raw)==norm(candidate):return True
 small=[norm(x) for x in re.split(r'\s+(?:ft\.?|feat\.?|&|n|and)\s+|,\s*|;',str(raw),flags=re.I)]
 return bool(small) and all(x and x in parts for x in small)

def strip_feature_credit(title):
 return re.sub(r'\s*[\(\[]\s*(?:feat\.?|ft\.?|with)\s+[^\)\]]+[\)\]]','',str(title),flags=re.I)

def title_ok(raw,artist,candidate,candidate_artist):
 if norm(raw)==norm(candidate):return True,'punctuation_case_diacritic_normalization'
 if norm(strip_feature_credit(raw))!=norm(strip_feature_credit(candidate)):return False,''
 # A feature-credit suffix can identify a real different version (e.g. Calm Down).
 # Only remove it when ALL dataset artists are already explicitly credited by source.
 apart=[norm(x) for x in str(candidate_artist).split(';')]
 rpart=[norm(x) for x in re.split(r'\s+(?:ft\.?|feat\.?|&|n|and)\s+|,\s*|;',str(artist),flags=re.I)]
 if set(apart)==set(rpart) and all(apart):return True,'feature_credit_suffix_all_artists_explicit'
 return False,'feature_credit_version_ambiguous'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--refresh-playlist',action='store_true',help='Refresh public Spotify embed metadata; never downloads preview audio');args=ap.parse_args()
 now=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
 if args.refresh_playlist:
  u='https://open.spotify.com/embed/playlist/1RIoKlZsye0xW3ZVpi8cQ9'
  content=urllib.request.urlopen(u,timeout=45).read()
  doc=html.fromstring(content);j=json.loads(doc.xpath('//script[@id="__NEXT_DATA__"]/text()')[0]);e=j['props']['pageProps']['state']['data']['entity']
  clean={k:e[k] for k in ['title','id','uri','type']}
  clean['trackList']=[{k:r[k] for k in ['uri','title','subtitle','duration']} for r in e['trackList']]
  (DATA/'playlist_loic_spotify.html').write_text('<html><script id="__NEXT_DATA__" type="application/json">'+json.dumps({'props':{'pageProps':{'state':{'data':{'entity':clean}}}}})+'</script></html>')
  (DATA/'playlist_loic_spotify_download.json').write_text(json.dumps(dict(source_url=u,collected_at_kst=now,downloaded_content_sha256=hashlib.sha256(content).hexdigest(),scope='public track metadata only; transient browser state and audio preview URLs omitted'),indent=2))
 elif (DATA/'linedance_collection_summary.json').exists():
  now=json.loads((DATA/'linedance_collection_summary.json').read_text())['collected_at_kst']
 entries=pd.read_csv(DATA/'linedance_playlist_entries.csv').fillna('')
 seeds=pd.read_csv(DATA/'linedance_seed_tracks.csv').fillna('')
 raw=pd.read_csv(DATA/'spotify_tracks_raw.csv')
 genres=raw.groupby('track_id').track_genre.agg(lambda x:'|'.join(sorted(set(x))))
 d=raw.drop_duplicates('track_id').copy().set_index('track_id',drop=False)
 d['title_n']=d.track_name.map(norm)
 d['title_base_n']=d.track_name.map(lambda x:norm(strip_feature_credit(x)))
 records=[];audit=[];sensitivity=[]

 def emit(row,source_rows,method,candidate_ids,sensitivity_only=False):
  ids=sorted(set(source_rows.source_id))
  output={k:row[k] for k in ['track_id','track_name','artists','album_name',*NUMERIC]}
  output.update(spotify_track_id=row.track_id,song_title=row.track_name,artist=row.artists,bpm=row.tempo,
   track_genre=genres.loc[row.track_id],source_ids='|'.join(ids),source_urls='|'.join(sorted(set(source_rows.source_url))),
   source_names='|'.join(sorted(set(source_rows.source_name))),playlist_urls='|'.join(sorted(set(source_rows.playlist_url))),
   source_entry_count=len(source_rows),collected_at_kst=now,danceability_source='Spotify Web API via maharshipandya public dataset snapshot',
   danceability_source_url=SCORE_URL,track_url='https://open.spotify.com/track/'+row.track_id,
   match_method=method,candidate_spotify_ids='|'.join(sorted(candidate_ids)),
   match_limitation=('No playlist track ID for this row; metadata match is not audio-fingerprint or ISRC verification' if method!='exact_playlist_spotify_id' else 'Exact Spotify ID appears in the public playlist embed'),
   primary_eligible=not sensitivity_only)
  (sensitivity if sensitivity_only else records).append(output)

 # Parse the linked playlist's public metadata; no audio preview bytes are accessed.
 spath=DATA/'playlist_loic_spotify.html'
 direct=pd.DataFrame()
 if spath.exists():
  t=html.fromstring(spath.read_bytes())
  payload=json.loads(t.xpath('//script[@id="__NEXT_DATA__"]/text()')[0])
  entity=payload['props']['pageProps']['state']['data']['entity']
  direct=pd.DataFrame([dict(source_position=i,spotify_track_id=x['uri'].split(':')[-1],title=x['title'],artist=x['subtitle'],duration_ms=x['duration']) for i,x in enumerate(entity['trackList'],1)])
  direct.to_csv(DATA/'playlist_loic_spotify_ids.csv',index=False)
  da=[]
  for _,r in direct.iterrows():
   found=r.spotify_track_id in d.index
   da.append(dict(**r.to_dict(),status='matched_exact_id' if found else 'id_absent_in_score_snapshot'))
   if not found:continue
   dr=d.loc[r.spotify_track_id]
   sr=pd.DataFrame([dict(source_id='loic_linked_spotify',source_name=entity['title']+' (linked by Loic tracker)',source_url=SOURCES['loic_tracker']['url'],playlist_url=SOURCES['loic_tracker']['playlist_url'])])
   emit(dr,sr,'exact_playlist_spotify_id',[dr.track_id])
  pd.DataFrame(da).to_csv(DATA/'linedance_direct_id_audit.csv',index=False)

 for _,s in seeds.iterrows():
  ar=dict(source_song_key=s.source_song_key,song_title_raw=s.song_title_raw,artist_raw=s.artist_raw,eligibility=s.eligibility)
  sr=entries[entries.source_song_key.eq(s.source_song_key)]
  if not (sr.eligibility=='eligible').any():
   audit.append(dict(**ar,status='excluded_source_ambiguity',candidate_count=0,candidate_ids=''));continue
  c=d[d.title_base_n.eq(norm(strip_feature_credit(s.song_title_raw)))].copy()
  c=c[[artist_ok(s.artist_raw,x) for x in c.artists]] if len(c) else c
  if len(c):
   decisions=[title_ok(s.song_title_raw,s.artist_raw,r.track_name,r.artists) for _,r in c.iterrows()]
   c=c[[v[0] for v in decisions]]
  cids=c.track_id.tolist()
  if not len(c):
   audit.append(dict(**ar,status='no_unambiguous_title_artist_candidate',candidate_count=0,candidate_ids=''));continue
  if len(c)==1:
   method='unique_title_artist_metadata'
   emit(c.iloc[0],sr,method,cids)
  elif len(c[NUMERIC].drop_duplicates())==1:
   method='equivalent_release_signature_sensitivity_only'
   emit(c.sort_index().iloc[0],sr,method,cids,True)
  else:method='excluded_multiple_versions_or_conflicting_features'
  audit.append(dict(**ar,status=method,candidate_count=len(c),candidate_ids='|'.join(sorted(cids)),candidate_titles='|'.join(sorted(set(c.track_name))),candidate_albums='|'.join(sorted(set(c.album_name)))))

 def consolidate(recs):
  out=[]
  for tid,group in pd.DataFrame(recs).groupby('track_id',sort=True):
   g=group.sort_values('match_method',key=lambda x:x.ne('exact_playlist_spotify_id'))
   r=g.iloc[0].to_dict()
   for col in ['source_ids','source_urls','source_names','playlist_urls','candidate_spotify_ids']:
    r[col]='|'.join(sorted({v for cell in g[col] for v in str(cell).split('|')}))
   r['source_entry_count']=int(g.source_entry_count.sum())
   out.append(r)
  return pd.DataFrame(out)
 primary=consolidate(records)
 primary.to_csv(DATA/'linedance_matches.csv',index=False)
 extended=consolidate(records+sensitivity)
 extended.to_csv(DATA/'linedance_matches_sensitivity.csv',index=False)
 pd.DataFrame(audit).to_csv(DATA/'linedance_match_audit.csv',index=False)
 # Save all candidate IDs so general controls can exclude uncertain positive songs.
 excluded={tid for a in audit for tid in a.get('candidate_ids','').split('|') if tid}
 if len(direct):excluded.update(direct.spotify_track_id)
 pd.DataFrame({'spotify_track_id':sorted(excluded)}).to_csv(DATA/'linedance_all_candidate_ids.csv',index=False)
 summary=dict(collected_at_kst=now,source_entries=len(entries),raw_unique_seeds=len(seeds),linked_playlist_ids=len(direct),primary_tracks=len(primary),sensitivity_tracks=len(extended),primary_match_methods=primary.match_method.value_counts().to_dict(),audit_status_counts=pd.DataFrame(audit).status.value_counts().to_dict(),measurement='External Spotify audio-feature snapshot; not model predictions',primary_limitation='Metadata uniqueness holds only within the downloaded score snapshot. Exact recording/version identity is only externally anchored for the direct playlist IDs. Multiple IDs with conflicting features are excluded.',sensitivity_limitation='Identical API numeric signature is a reproducible release-equivalence heuristic, not an audio fingerprint. These extra rows are not in the primary cohort.',source_bias='Convenience sample from three creators/venues, English-language country/pop focus, heavy score-snapshot availability bias; not a population-random sample')
 (DATA/'linedance_collection_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
