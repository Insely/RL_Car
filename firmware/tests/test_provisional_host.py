import contextlib,csv,io,runpy,sys,tempfile,types,unittest,zlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import rl_monitor as m
class ProvisionalHost(unittest.TestCase):
 def session(self,requested='shadow',firmware='shadow',fault=None,nonzero=False,forward=0,turn=0):
  capture={'writes':[],'commands':[]};clock=types.SimpleNamespace(t=0.)
  class Port:
   in_waiting=0;active=False;start=None;count=0
   def __init__(self,*a,**kw):pass
   def __enter__(self):return self
   def __exit__(self,*a):pass
   def reset_input_buffer(self):pass
   def write(self,p):
    flags=m.struct.unpack_from('<I',p,16)[0];capture['commands'].append(m.struct.unpack_from('<ffI',p,8));capture['writes'].append((clock.t,flags));self.active=flags==3
    if self.active and self.start is None:self.start=clock.t
    return len(p)
   def read(self,n):
    clock.t+=.004;done=firmware=='trial' and self.start is not None and clock.t-self.start>=5
    active=self.active and not done;self.count+=2*active
    vals=dict.fromkeys(m.FIELDS,0);flags=0x603|(8 if firmware in ('trial','remote') else 0)|(4096 if firmware=='remote' else 0)|(2052 if active else 0)
    vals.update(sequence=round(clock.t*250),time_us=round(clock.t*1e6)+1000000,fault=fault or (112 if done else (0 if active else 100)),flags=flags,imu_status=2,inference_count=self.count,predicted_left=100,predicted_right=-100,sent_left=100 if (active and firmware=='trial') or nonzero else 0,sent_right=-100 if active and firmware=='trial' else 0)
    p=m.WIRE_V2.pack(b'RLT2',*[vals[k] for k in m.FIELDS[:-1]]);return p[:-4]+m.struct.pack('<I',zlib.crc32(p[:-4]))
  serial=types.SimpleNamespace(Serial=Port,EIGHTBITS=8,PARITY_NONE='N',STOPBITS_ONE=1,SerialException=OSError)
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'log.csv';argv=['monitor','--port','FAKE','--'+requested,'--seconds','8' if requested=='trial' else '1','--csv',str(path),'--forward',str(forward),'--turn',str(turn)]
   with patch.dict(sys.modules,{'serial':serial}),patch.object(sys,'argv',argv),patch('time.monotonic',side_effect=lambda:clock.t),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
    try:runpy.run_path(str(ROOT/'tools/rl_monitor.py'),run_name='__main__')
    except (RuntimeError,SystemExit) as e:capture['error']=e
   capture['rows']=list(csv.DictReader(io.StringIO(path.read_text()))) if path.exists() else []
  return capture
 def test_shadow_requests_and_final_disarm(self):
  c=self.session();self.assertNotIn('error',c);self.assertTrue(any(f==3 for t,f in c['writes']));self.assertEqual([f for t,f in c['writes'][-3:]],[0,0,0]);self.assertTrue(all(r['sent_left']=='0' for r in c['rows']))
 def test_shadow_rejects_powered_profile(self):
  c=self.session(firmware='trial');self.assertIsInstance(c.get('error'),RuntimeError);self.assertTrue(all(f==0 for t,f in c['writes']))
 def test_trial_rejects_zero_profile(self):
  c=self.session(requested='trial');self.assertIsInstance(c.get('error'),RuntimeError);self.assertTrue(all(f==0 for t,f in c['writes']))
 def test_trial_done_stays_disarmed(self):
  c=self.session('trial','trial');self.assertNotIn('error',c);self.assertTrue(any(int(r['fault'])==112 for r in c['rows']));self.assertTrue(all(f==0 for t,f in c['writes'] if t>5.35));self.assertEqual([f for t,f in c['writes'][-3:]],[0,0,0])
 def test_shadow_nonzero_fails(self):self.assertIsInstance(self.session(nonzero=True).get('error'),RuntimeError)
 def test_trial_fault_blocks_arm(self):
  c=self.session('trial','trial',fault=102);self.assertIsInstance(c.get('error'),RuntimeError);self.assertTrue(all(f==0 for t,f in c['writes']))
 def test_plain_arm_refused_on_provisional_profile(self):
  c=self.session('arm','trial');self.assertIsInstance(c.get('error'),RuntimeError);self.assertTrue(all(f==0 for t,f in c['writes']))
 def test_passive_remote_logging_sends_nothing(self):
  c=self.session('listen-only','remote');self.assertNotIn('error',c);self.assertEqual(c['writes'],[]);self.assertTrue(c['rows'])
 def test_remote_rejects_host_control(self):
  for mode in ('arm','shadow','trial','diagnostic'):
   c=self.session(mode,'remote');self.assertIsInstance(c.get('error'),RuntimeError);self.assertTrue(all(f==0 for t,f in c['writes']))
 def test_full_model_diagnostic_command_range(self):
  c=self.session('diagnostic','shadow',forward=1.,turn=1.5);self.assertNotIn('error',c);self.assertIn((1.,1.5,11),c['commands'])
 def test_diagnostic_rejects_beyond_model_range(self):
  c=self.session('diagnostic','shadow',forward=1.001);self.assertIsInstance(c.get('error'),SystemExit);self.assertFalse(c['writes'])
if __name__=='__main__':unittest.main()
