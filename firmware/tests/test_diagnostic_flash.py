"""Validate flash guards with temporary files; never execute OpenOCD."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('flash',ROOT/'tools/flash_diagnostic.py');flash=importlib.util.module_from_spec(spec);spec.loader.exec_module(flash)
class FlashGuard(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.config=self.root/'User/RL/rl_config.h';self.config.parent.mkdir(parents=True)
        self.config.write_text('\n'.join(f'#define {k} {v}' for k,v in flash.REQUIRED.items()))
        self.elf=self.root/'build/RL_Release/RL_car.elf';self.elf.parent.mkdir(parents=True);self.elf.write_bytes(b'validated test fixture')
        self.report={'output_enabled':False,'bench_enabled':False,'diagnostic_enabled':True,
                     'firmware_sha256':{'RL_car.elf':hashlib.sha256(self.elf.read_bytes()).hexdigest()}}
        self.reportfile=self.root/'VALIDATION.json';self.reportfile.write_text(json.dumps(self.report))
    def test_accept_matching_zero_output_build(self):self.assertEqual(flash.validate_build(self.root,'Release'),self.elf)
    def test_reject_output_gate_change(self):
        self.config.write_text(self.config.read_text().replace('RL_OUTPUT_ENABLED 0','RL_OUTPUT_ENABLED 1'))
        with self.assertRaises(ValueError):flash.validate_build(self.root,'Release')
    def test_reject_changed_firmware(self):
        self.elf.write_bytes(b'unreviewed firmware')
        with self.assertRaises(ValueError):flash.validate_build(self.root,'Release')
    def test_reject_non_diagnostic_report(self):
        self.report['diagnostic_enabled']=False;self.reportfile.write_text(json.dumps(self.report))
        with self.assertRaises(ValueError):flash.validate_build(self.root,'Release')
    def test_powered_debug_refused_by_diagnostic_flasher(self):
        (self.root/'CMakePresets.json').write_text(json.dumps({'configurePresets':[{'name':'Debug','cacheVariables':{'RL_FIRMWARE_PROFILE':'remote'}}]}))
        with self.assertRaisesRegex(ValueError,'powered remote'):flash.validate_build(self.root,'Debug')
if __name__=='__main__':unittest.main()
