import unittest, tempfile, pathlib, csv, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from adopt_clip30_labels import run,EXPECTED
class TestClip30(unittest.TestCase):
 def test_output_keeps_label_and_provenance(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);source=p/'src.csv';dest=p/'out.csv';keys=['track_id','decision_status','beginner_binary','s_stage1_selected',*EXPECTED]
   with source.open('w',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerow(dict(track_id='2',decision_status='labeled',beginner_binary='1',s_stage1_selected='',**EXPECTED));w.writerow(dict(track_id='3',decision_status='hold',beginner_binary='',s_stage1_selected='',**EXPECTED))
   self.assertEqual(run(source,dest),{'0':0,'1':1,'hold':1})
   with dest.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
   self.assertEqual([r['beginner_binary'] for r in rows],['1',''])
   self.assertEqual(rows[0]['selection_policy'],'none')
   with self.assertRaises(ValueError):run(source,dest)
 def test_reject_bad_reference(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);s=p/'i.csv';keys=['track_id','decision_status','beginner_binary','s_stage1_selected',*EXPECTED]
   with s.open('w') as f:
    w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerow(dict(track_id='2',decision_status='labeled',beginner_binary='1',s_stage1_selected='',**dict(EXPECTED,reference_sha256='0'*64)))
   with self.assertRaisesRegex(ValueError,'reference_sha256'):run(s,p/'o.csv')
if __name__=='__main__':unittest.main()
