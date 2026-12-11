"""Drive the real logger against simulated RLT1/RLT2 serial sessions; never hardware."""
import contextlib
import csv
import importlib.util
import io
from pathlib import Path
import runpy
import struct
import sys
import tempfile
import types
import unittest
import zlib
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('monitor',ROOT/'tools/rl_monitor.py');monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)
class DiagnosticHost(unittest.TestCase):
    def session(self, scenario='healthy',extra=(),mode='diagnostic'):
        capture={'writes':[],'resets':0};clock=types.SimpleNamespace(t=0.)
        class Port:
            in_waiting=0
            active=False
            count=0
            command_flags=0
            bench_start=None
            def __init__(self,*a,**kw):pass
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def reset_input_buffer(self):capture['resets']+=1
            def write(self,p):
                flags=struct.unpack_from('<I',p,16)[0];capture['writes'].append((clock.t,flags));self.command_flags=flags;self.active=flags in (3,7,11)
                if flags==7 and self.bench_start is None:self.bench_start=clock.t
                return len(p)
            def read(self,n):
                clock.t+=.004
                if scenario=='loss' and .45<=clock.t<.75:return b''
                self.count+=int(self.active and self.command_flags==11)*2
                vals=dict.fromkeys(monitor.FIELDS,0)
                vals.update(sequence=int(clock.t*250),time_us=int(clock.t*1e6)+1000000,
                            fault=0 if self.active else 100,flags=0x303 if self.active else 0x203,
                            imu_status=2,inference_count=self.count,raw_action_left=.2,raw_action_right=-.3,
                            policy_torque_left_nm=.012,policy_torque_right_nm=-.018)
                if mode=='bench':
                    done=self.bench_start is not None and clock.t-self.bench_start>=.1
                    vals['fault']=110 if done else (0 if self.active else 100)
                    vals['flags']=0x20f if self.active and not done else 0x20b
                    vals['sent_left']=1638 if self.active and not done else 0
                if scenario=='imu_fault':vals.update(fault=102,imu_status=3,imu_init_error=6)
                if scenario=='reset' and clock.t>.45:vals['time_us']-=1200000
                if scenario=='nonzero' and self.active:vals['sent_left']=1
                if scenario=='can_fault':vals['fault']=103
                if scenario=='overrun' and self.active:vals['fault']=107
                version=1 if scenario=='legacy' else 2
                fields=monitor.LEGACY_FIELDS if version==1 else monitor.FIELDS[:-1]
                wire=monitor.WIRE_V1 if version==1 else monitor.WIRE_V2
                p=wire.pack(b'RLT1' if version==1 else b'RLT2',*[vals[k] for k in fields])
                return p[:-4]+struct.pack('<I',zlib.crc32(p[:-4]))
        serial=types.SimpleNamespace(Serial=Port,EIGHTBITS=8,PARITY_NONE='N',STOPBITS_ONE=1,SerialException=OSError)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'log.csv'
            mode_args=['--diagnostic'] if mode=='diagnostic' else (['--arm','--bench-left-a','2','--bench-right-a','0'] if mode=='bench' else ['--arm'])
            argv=['rl_monitor.py','--port','FAKE',*mode_args,'--seconds','1','--csv',str(output),*extra]
            with patch.dict(sys.modules,{'serial':serial}),patch.object(sys,'argv',argv),patch('time.monotonic',side_effect=lambda:clock.t),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                try:runpy.run_path(str(ROOT/'tools/rl_monitor.py'),run_name='__main__')
                except (SystemExit,RuntimeError) as exc:capture['error']=exc
            capture['rows']=list(csv.DictReader(io.StringIO(output.read_text()))) if output.exists() else []
        return capture
    def test_handshake_inference_request_and_final_disarm(self):
        c=self.session();self.assertNotIn('error',c);self.assertEqual(c['resets'],1)
        self.assertTrue(any(f==11 for _,f in c['writes']))
        self.assertTrue(all(f==0 for t,f in c['writes'] if t<.3))
        self.assertTrue(all(f in (0,11) for _,f in c['writes']))
        self.assertEqual([f for _,f in c['writes'][-3:]],[0,0,0])
        active=[r for r in c['rows'] if int(r['flags'])&256]
        self.assertTrue(active);self.assertGreater(int(active[-1]['inference_count']),100)
        self.assertTrue(all(r['sent_left']==r['sent_right']=='0' for r in c['rows']))
    def test_board_reset_cannot_restart_diagnostic(self):
        c=self.session('reset');self.assertTrue(any(f==11 for _,f in c['writes']))
        self.assertTrue(all(f==0 for t,f in c['writes'] if t>.46))
    def test_telemetry_loss_cannot_restart_after_recovery(self):
        c=self.session('loss');self.assertTrue(any(f==11 for _,f in c['writes']))
        self.assertTrue(all(f==0 for t,f in c['writes'] if t>.62))
    def test_legacy_firmware_rejected_before_diagnostic(self):
        c=self.session('legacy');self.assertIsInstance(c.get('error'),SystemExit)
        self.assertTrue(all(f==0 for _,f in c['writes']))
    def test_nonzero_diagnostic_report_stops_stream(self):
        c=self.session('nonzero');self.assertIsInstance(c.get('error'),RuntimeError)
        self.assertEqual([f for _,f in c['writes'][-3:]],[0,0,0])
    def test_can_fault_rejects_inactive_diagnostic_capture(self):
        c=self.session('can_fault');self.assertIsInstance(c.get('error'),RuntimeError)
        self.assertIn('CAN (103)',str(c['error']))
        self.assertTrue(all(f==0 for _,f in c['writes']))
    def test_overrun_stops_and_disarms(self):
        c=self.session('overrun');self.assertIsInstance(c.get('error'),RuntimeError)
        self.assertIn('OVERRUN (107)',str(c['error']))
        self.assertEqual([f for _,f in c['writes'][-3:]],[0,0,0])
    def test_diagnostic_and_arm_are_exclusive(self):
        c=self.session(extra=['--arm']);self.assertIsInstance(c.get('error'),SystemExit);self.assertFalse(c['writes'])
    def test_diagnostic_and_bench_are_exclusive(self):
        c=self.session(extra=['--bench-left-a','.1']);self.assertIsInstance(c.get('error'),SystemExit);self.assertFalse(c['writes'])
    def test_imu_fault_blocks_bench_before_arm(self):
        c=self.session('imu_fault',mode='bench');self.assertIsInstance(c.get('error'),RuntimeError)
        self.assertIn('IMU (102)',str(c['error']));self.assertTrue(c['rows'])
        self.assertTrue(all(f==0 for _,f in c['writes']))
    def test_bench_done_is_expected_and_final_disarm_sent(self):
        c=self.session(mode='bench');self.assertNotIn('error',c)
        self.assertTrue(any(f==7 for _,f in c['writes']))
        self.assertTrue(any(int(r['fault'])==110 for r in c['rows']))
        self.assertEqual([f for _,f in c['writes'][-3:]],[0,0,0])
    def test_can_fault_blocks_plain_arm(self):
        c=self.session('can_fault',mode='arm');self.assertIsInstance(c.get('error'),RuntimeError)
        self.assertIn('CAN (103)',str(c['error']));self.assertTrue(all(f==0 for _,f in c['writes']))
    def test_overrun_stops_active_bench(self):
        c=self.session('overrun',mode='bench');self.assertIsInstance(c.get('error'),RuntimeError)
        self.assertIn('OVERRUN (107)',str(c['error']))
        self.assertEqual([f for _,f in c['writes'][-3:]],[0,0,0])
if __name__=='__main__':unittest.main()
