"""Exercise logger serial options with a fake port, never a physical device."""
import contextlib
import io
from pathlib import Path
import runpy
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
class HostUART(unittest.TestCase):
    def run_logger(self, extra):
        captured={}
        class Port:
            in_waiting=0
            def __init__(self,*args,**kwargs):captured.update(args=args,kwargs=kwargs,writes=[],input_resets=0)
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def reset_input_buffer(self):captured['input_resets']+=1
            def read(self,size):return b''
            def write(self,data):captured['writes'].append(data);return len(data)
        serial=types.SimpleNamespace(Serial=Port,EIGHTBITS=8,PARITY_NONE='N',STOPBITS_ONE=1,SerialException=OSError)
        with tempfile.TemporaryDirectory() as tmp:
            argv=['rl_monitor.py','--port','FAKE','--seconds','.001','--csv',str(Path(tmp)/'log.csv')]+extra
            with patch.dict(sys.modules,{'serial':serial}),patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(ROOT/'tools/rl_monitor.py'),run_name='__main__')
            self.assertEqual(len((Path(tmp)/'log.csv').read_text().splitlines()),1)
        return captured
    def test_default_uart_baud_and_binary_safe_flow_control(self):
        c=self.run_logger([])
        self.assertEqual(c['args'],('FAKE',921600))
        for name in ('xonxoff','rtscts','dsrdtr'):self.assertFalse(c['kwargs'][name])
        self.assertEqual((c['kwargs']['bytesize'],c['kwargs']['parity'],c['kwargs']['stopbits']),(8,'N',1))
        self.assertGreaterEqual(c['args'][1],176*250*10*1.2)
        self.assertEqual(c['input_resets'],1)
        self.assertGreaterEqual(len(c['writes']),3)
        for p in c['writes']:self.assertEqual(struct.unpack_from('<I',p,16)[0],0)
    def test_explicit_baud_option(self):
        self.assertEqual(self.run_logger(['--baud','1000000'])['args'][1],1000000)
    def test_existing_csv_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'existing.csv';output.write_text('original log\n')
            serial=types.SimpleNamespace(Serial=lambda *a,**kw:self.fail('serial opened before CSV overwrite check'))
            argv=['rl_monitor.py','--port','FAKE','--csv',str(output)]
            with patch.dict(sys.modules,{'serial':serial}),patch.object(sys,'argv',argv),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                runpy.run_path(str(ROOT/'tools/rl_monitor.py'),run_name='__main__')
            self.assertEqual(output.read_text(),'original log\n')
if __name__=='__main__':unittest.main()
