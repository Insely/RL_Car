import contextlib,csv,hashlib,io,json,sys,tempfile,unittest,zlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import rl_monitor as m
from check_shadow_log import check_shadow
from flash_profile import validate
class ShadowCheck(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=[]
  for i in range(15000):
   r=dict.fromkeys(m.FIELDS,0);r.update(sequence=i,time_us=1000000+i*4000,fault=0,flags=0xe07,imu_status=2,inference_count=i*2,imu_age_us=1000,left_age_us=1000,right_age_us=1000,max_complete_loop_us=1000,stack_words=2000,predicted_left=120,predicted_right=-120,protocol_version=2)
   r['crc32']=cls.crc(r);cls.rows.append(r)
 @staticmethod
 def crc(r):
  b=m.WIRE_V2.pack(b'RLT2',*[r[k] for k in m.FIELDS[:-1]]);return zlib.crc32(b[:-4])
 def check(self,change=None):
  with tempfile.TemporaryDirectory() as d:
   rows=[dict(r) for r in self.rows]
   if change:change(rows)
   p=Path(d)/'shadow.csv'
   with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=m.FIELDS);w.writeheader();w.writerows(rows)
   return check_shadow(p)
 def test_complete_nominal_shadow(self):self.assertTrue(self.check()['passed'])
 def test_nonzero_current_rejected(self):
  def change(r):r[100]['sent_left']=1;r[100]['crc32']=self.crc(r[100])
  with self.assertRaises(ValueError):self.check(change)
 def test_short_record_rejected(self):
  with self.assertRaises(ValueError):self.check(lambda r:r.__delitem__(slice(1000,None)))
 def test_crc_and_gap_rejected(self):
  with self.assertRaises(ValueError):self.check(lambda r:r[100].update(sequence=102))
  def change(r):r[100]['sequence']=102;r[100]['crc32']=self.crc(r[100])
  with self.assertRaises(ValueError):self.check(change)
 def test_timing_margin_rejected(self):
  def change(r):r[100]['max_complete_loop_us']=1900;r[100]['crc32']=self.crc(r[100])
  with self.assertRaises(ValueError):self.check(change)
class ProfileGuard(unittest.TestCase):
 def test_profile_and_source_hash_guards(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);p=r/'build/RL_Release/RL_car.elf';p.parent.mkdir(parents=True);p.write_bytes(b'valid');(r/'source.h').write_bytes(b'source')
   v={'profiles':{'shadow':{'elf':'build/RL_Release/RL_car.elf','output_enabled':False,'bench_enabled':False,'sha256':hashlib.sha256(b'valid').hexdigest()}},'profile_source_sha256':{'source.h':hashlib.sha256(b'source').hexdigest()}}
   (r/'VALIDATION.json').write_text(json.dumps(v));self.assertEqual(validate(r,'shadow'),p)
   p.write_bytes(b'bad')
   with self.assertRaises(ValueError):validate(r,'shadow')
   p.write_bytes(b'valid');(r/'source.h').write_bytes(b'changed')
   with self.assertRaises(ValueError):validate(r,'shadow')
 def test_remote_profile_requires_powered_debug_identity(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);p=r/'build/RL_Debug/RL_car.elf';p.parent.mkdir(parents=True);p.write_bytes(b'remote')
   entry={'elf':'build/RL_Debug/RL_car.elf','output_enabled':True,'bench_enabled':False,'remote_enabled':True,'sha256':hashlib.sha256(b'remote').hexdigest()}
   v={'profiles':{'remote':entry},'profile_source_sha256':{}}
   (r/'VALIDATION.json').write_text(json.dumps(v));self.assertEqual(validate(r,'remote'),p)
   entry['remote_enabled']=False;(r/'VALIDATION.json').write_text(json.dumps(v))
   with self.assertRaises(ValueError):validate(r,'remote')
 def test_trial_flash_requires_explicit_prerequisites(self):
  import flash_profile as f
  with patch.object(f,'validate',return_value=Path('/tmp/test.elf')),patch.object(f.subprocess,'run') as run,patch.object(sys,'argv',['flash','--profile','trial','--check-only']),contextlib.redirect_stderr(io.StringIO()):
   with self.assertRaises(SystemExit):f.main()
   run.assert_not_called()
 def test_trial_check_only_checks_shadow_without_flash(self):
  import flash_profile as f
  argv=['flash','--profile','trial','--check-only','--shadow-csv','/tmp/test.csv','--protected-ground-rig','--independent-cutoff']
  with patch.object(f,'validate',return_value=Path('/tmp/test.elf')),patch.object(f,'check_shadow',return_value={'source':'test'}) as check,patch.object(f.subprocess,'run') as run,patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):
   f.main();check.assert_called_once();run.assert_not_called()
if __name__=='__main__':unittest.main()
