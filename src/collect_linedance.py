"""Collect factual track metadata from three publicly documented line-dance sources.

Source selection is independent of Danceability. Reads cached HTML (or downloads it
with --refresh). Renegades HTTP403 is handled by a preserved web-reader table export,
not by bypassing access controls. No audio is downloaded by this script.
"""
from __future__ import annotations
import argparse, hashlib, html as html_std, json, re, unicodedata, urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
from lxml import html

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'external'
SOURCES={
 'rocking_horse':{'url':'https://stepsandsounds.com/line-dancing-at-the-rocking-horse-bar-grill/','name':'Rocking Horse Bar and Grill weekly DJ history, Vernon CT','file':'playlist_rockinghorse.html','kind':'actual_DJ_history','selection':'All explicitly (L)-tagged entries in all posted histories on the downloaded page; (P)-only entries excluded'},
 'renegades':{'url':'https://www.renegadeswpb.com/library/','name':'Renegades Country Bar and Grill line dance library, West Palm Beach FL','file':'playlist_renegades_web_rows.txt','kind':'venue_line_dance_repertoire','selection':'All specific song and artist rows across both levels, excluding circle-dance-only and unspecified many-song rows'},
 'loic_tracker':{'url':'https://www.loic.lescoat.me/linedance-tracker/','name':'Loic Lescoat line-dance tracker and linked playlist','file':'playlist_loic.html','kind':'personal_dance_playlist_with_tutorials','selection':'All rows in the posted tracker; ambiguous lists of alternative songs retained in audit and excluded from exact matching','playlist_url':'https://open.spotify.com/playlist/1RIoKlZsye0xW3ZVpi8cQ9'}
}

def norm(s):
 s=unicodedata.normalize('NFKD',html_std.unescape(str(s))).casefold()
 s=''.join(c for c in s if not unicodedata.combining(c))
 return ''.join(c for c in s if c.isalnum())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--refresh',action='store_true');args=ap.parse_args()
 now=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
 prior={}
 if (DATA/'playlist_source_manifest.json').exists():
  prior=json.loads((DATA/'playlist_source_manifest.json').read_text())
  if not args.refresh:now=prior['collected_at_kst']
 for key,s in SOURCES.items():
  f=DATA/s['file']
  if args.refresh and s['file'].endswith('.html'):
   content=urllib.request.urlopen(s['url'],timeout=45).read()
   s['downloaded_content_sha256']=hashlib.sha256(content).hexdigest()
   doc=html.fromstring(content)
   nodes=doc.xpath('//table') if key=='loic_tracker' else [p for p in doc.xpath('//p') if 'VirtualDJ History' in p.text_content()]
   f.write_text('<html><body>'+'\n'.join(html.tostring(p,encoding='unicode') for p in nodes)+'</body></html>')
  if not f.exists():raise FileNotFoundError(f)
  old=prior.get('sources',{}).get(key,{})
  s.setdefault('downloaded_content_sha256',old.get('downloaded_content_sha256',old.get('sha256')))
  s.update(collected_at_kst=now,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),snapshot_scope='Factual playlist table or DJ-history metadata only; navigation and unrelated prose omitted',license='No explicit license found for source page; factual bibliographic metadata only; audio not included')
 rows=[]
 def add(source,title,artist,dance,source_row,**kwargs):
  s=SOURCES[source]
  rows.append(dict(source_id=source,source_name=s['name'],source_kind=s['kind'],source_url=s['url'],playlist_url=s.get('playlist_url',s['url']),source_row=source_row,song_title_raw=title.strip(),artist_raw=artist.strip(),dance_name=dance.strip(),collected_at_kst=now,**kwargs))
 t=html.fromstring((DATA/SOURCES['rocking_horse']['file']).read_bytes())
 for p in t.xpath('//p'):
  raw=html.tostring(p,encoding='unicode')
  if 'VirtualDJ History' not in raw:continue
  raw=re.sub(r'<br\s*/?>','\n',raw)
  lines=html.fromstring(raw).text_content().splitlines()
  date=re.search(r'VirtualDJ History (\d{4}/\d{2}/\d{2})',lines[0])
  if not date:continue
  for num,line in enumerate(lines):
   line=html_std.unescape(line).strip()
   if '(L)' not in line:continue
   m=re.match(r'(\d{1,2}:\d{2})\s*:\s*(.*?)\s+-\s+(.*?)\s+-\s*(.*)',line)
   if not m:continue
   time,title,artist,desc=m.groups()
   # DJ exported a literal 'Line Dance' field between title and credited artist.
   # Recover the actual artist from the same source line; never infer from scores.
   correction=''
   if artist=='Line Dance' and ' - ' in desc:
    artist,desc=desc.split(' - ',1)
    correction='removed_literal_Line_Dance_export_field'
   add('rocking_horse',title,artist,desc,f'{date[1]} {time}',event_date=date[1].replace('/','-'),source_line=line,eligibility='eligible',parse_correction=correction)
 for num,line in enumerate((DATA/SOURCES['renegades']['file']).read_text().splitlines(),1):
  cells=[x.strip() for x in line.split('|')]
  if len(cells)!=6 or cells[0] in ['Dance','---']:continue
  dance,choreo,steps,title,artist,video=cells
  if not title or not artist:continue
  eligibility='eligible'
  if 'Circle Dance' in dance:eligibility='excluded_circle_dance'
  if artist=='Many' or 'many others' in title or '|' in title:eligibility='ambiguous_multiple_songs'
  add('renegades',title,artist,dance,str(num),event_date='',source_line=' | '.join([dance,title,artist]),eligibility=eligibility)
 t=html.fromstring((DATA/SOURCES['loic_tracker']['file']).read_bytes())
 for num,tr in enumerate(t.xpath('//tbody/tr'),1):
  cells=[c.text_content().strip() for c in tr.xpath('./td')]
  if len(cells)!=3:continue
  dance,title,artist=cells
  eligibility='eligible'
  if 'etc.' in title or title in ['Dizzy, Bring Down The House','Good Girl, Last Night','Payphone, Salt']:
   eligibility='ambiguous_multiple_songs'
  add('loic_tracker',title,artist,dance,str(num),event_date='',source_line=' | '.join(cells),eligibility=eligibility,tutorial_url=tr.xpath('.//a/@href')[0] if tr.xpath('.//a/@href') else '')
 d=pd.DataFrame(rows)
 d['source_song_key']=[norm(t)+'|'+norm(a) for t,a in zip(d.song_title_raw,d.artist_raw)]
 d.to_csv(DATA/'linedance_playlist_entries.csv',index=False)
 unique=d.drop_duplicates('source_song_key').copy()
 unique.to_csv(DATA/'linedance_seed_tracks.csv',index=False)
 (DATA/'playlist_source_manifest.json').write_text(json.dumps(dict(collected_at_kst=now,selection_rule='Sources fixed before inspecting or matching any Danceability scores; include all eligible entries, deduplicate title/artist only for seed matching; retain ambiguous titles in audit',sources=SOURCES,counts=dict(entries=len(d),unique_title_artist=len(unique),by_source=d.groupby('source_id').size().to_dict())),ensure_ascii=False,indent=2))
 print(json.dumps(dict(entries=len(d),unique_title_artist=len(unique),by_source=d.groupby('source_id').size().to_dict())))

if __name__=='__main__':main()
