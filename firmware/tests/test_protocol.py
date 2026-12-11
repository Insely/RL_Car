"""Cross-check Python command encoder against the firmware C streaming decoder."""
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rl_monitor',ROOT/'tools/rl_monitor.py')
monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)
class Command(ctypes.Structure):
    _fields_=[('sequence',ctypes.c_uint32),('flags',ctypes.c_uint32),('time_us',ctypes.c_uint32),('forward',ctypes.c_float),('turn',ctypes.c_float)]
class Link(ctypes.Structure):
    _fields_=[('bytes',ctypes.c_uint8*24),('used',ctypes.c_uint),('last_sequence',ctypes.c_uint32),('have_sequence',ctypes.c_int)]
class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        library=Path(cls.temp.name)/'protocol.so'
        flags=['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC']
        # An explicit SDK supports machines with an older Apple linker and newer default SDK.
        if sys.platform=='darwin':
            sdk=os.environ.get('SDKROOT') or subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip()
            flags+=['-isysroot',sdk]
        subprocess.run(flags+['-I'+str(ROOT/'User/RL'),str(ROOT/'User/RL/rl_protocol.c'),'-o',str(library)],check=True)
        cls.lib=ctypes.CDLL(str(library))
        cls.lib.rl_link_byte.argtypes=[ctypes.POINTER(Link),ctypes.c_uint8,ctypes.c_uint32,ctypes.POINTER(Command)]
    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()
    def setUp(self): self.link=Link()
    def feed(self,data,arrival=1234):
        found=[]
        for byte in data:
            c=Command()
            if self.lib.rl_link_byte(ctypes.byref(self.link),byte,arrival,ctypes.byref(c)):found.append(c)
        return found
    def test_crc_fragments_and_units(self):
        p=monitor.command_packet(42,.125,-.5,3)
        self.assertEqual(self.feed(p[:9]),[])
        c=self.feed(p[9:],2345)[0]
        self.assertEqual((c.sequence,c.flags,c.time_us),(42,3,2345))
        self.assertEqual((c.forward,c.turn),(.125,-.5))
    def test_garbage_corruption_and_resync(self):
        bad=bytearray(monitor.command_packet(2,.1,.2,3));bad[10]^=64
        out=self.feed(b'noise'+bad+monitor.command_packet(3,.2,.3,3))
        self.assertEqual([c.sequence for c in out],[3])
    def test_inserted_and_missing_bytes(self):
        packet=monitor.command_packet(2,0,0,3)
        good=monitor.command_packet(3,0,0,3)
        self.assertEqual([c.sequence for c in self.feed(packet[:8]+b'!'+packet[8:]+good)],[3])
        self.link=Link()
        self.assertEqual([c.sequence for c in self.feed(packet[:9]+packet[10:]+good)],[3])
    def test_sequence_duplicate_stale_wrap(self):
        self.assertEqual(len(self.feed(monitor.command_packet(0xfffffffe,0,0,3))),1)
        self.assertEqual(self.feed(monitor.command_packet(0xfffffffe,0,0,3)),[])
        self.assertEqual(self.feed(monitor.command_packet(0xfffffffd,0,0,3)),[])
        self.assertEqual(len(self.feed(monitor.command_packet(1,0,0,3))),1)
    def test_nan_and_unknown_flags(self):
        for v,flags in [(float('nan'),3),(float('inf'),3),(0,16),(0,15)]:
            payload=struct.pack('<4sIffI',b'RLC1',3,v,0,flags)
            self.assertEqual(self.feed(payload+struct.pack('<I',zlib.crc32(payload))),[])
    def test_bench_and_disarm_sequence_reset(self):
        self.assertEqual(self.feed(monitor.command_packet(100,0,0,7))[0].flags,7)
        self.assertEqual(self.feed(monitor.command_packet(1,0,0,0))[0].flags,0)
        self.assertEqual(self.feed(monitor.command_packet(2,0,0,3))[0].sequence,2)
    def test_old_telemetry_reserved_bytes_remain_compatible(self):
        legacy=struct.Struct('<4s12I15f8h2B2x3I')
        values=[b'RLT1']+[0]*12+[0.0]*15+[0]*8+[30,31]+[123,456,0]
        values[1+12+13]=38.875  # IMU temperature, unchanged wire offset
        raw=legacy.pack(*values);raw=raw[:-4]+struct.pack('<I',zlib.crc32(raw[:-4]))
        row=monitor.TelemetryDecoder().feed(raw)[0]
        self.assertEqual((row['imu_status'],row['imu_init_error']),(0,0))
        self.assertEqual(row['imu_temp_c'],38.875)
        self.assertEqual((row['rx_count_left'],row['rx_count_right']),(123,456))

    def test_diagnostic_command_and_mixed_telemetry(self):
        c=self.feed(monitor.command_packet(10,.1,-.2,11))[0]
        self.assertEqual(c.flags,11)
        with self.assertRaises(ValueError):monitor.command_packet(11,0,0,15)
        values=[b'RLT2']+[0]*12+[0.0]*15+[0]*8+[0]*4+[10,20]+[.2,-.4,.012,-.024]+[777,1020,1234,1500,0]
        raw=monitor.WIRE_V2.pack(*values);raw=raw[:-4]+struct.pack('<I',zlib.crc32(raw[:-4]))
        legacy=[b'RLT1']+[0]*12+[0.0]*15+[0]*8+[0]*4+[0]*3
        old=monitor.WIRE_V1.pack(*legacy);old=old[:-4]+struct.pack('<I',zlib.crc32(old[:-4]))
        decoder=monitor.TelemetryDecoder()
        self.assertEqual(decoder.feed(b'noise'+raw[:100]),[])
        rows=decoder.feed(raw[100:]+old+raw)
        self.assertEqual([v['protocol_version'] for v in rows],[2,1,2])
        self.assertIsNone(rows[1]['inference_count'])
        self.assertEqual(rows[0]['inference_count'],1020)
        self.assertEqual(rows[0]['max_complete_loop_us'],1500)
        self.assertAlmostEqual(rows[0]['policy_torque_right_nm'],-.024,places=6)
        bad=bytearray(raw);bad[145]^=1
        self.assertEqual(len(decoder.feed(bad+old+raw)),2)

    def test_boot_reset_bitmap_keeps_mode_bits(self):
        flags=((1|8)<<16)|0x303
        self.assertEqual(monitor.decode_boot_reset(flags),'IWDG+PIN')
        self.assertEqual(flags&0x3ff,0x303)
        values=[b'RLT2']+[0]*12+[0.0]*15+[0]*8+[0]*4+[0]*2+[0.0]*4+[0]*5
        values[1+monitor.FIELDS.index('flags')]=flags
        raw=monitor.WIRE_V2.pack(*values)
        raw=raw[:-4]+struct.pack('<I',zlib.crc32(raw[:-4]))
        row=monitor.TelemetryDecoder().feed(raw)[0]
        self.assertEqual(row['flags'],flags)
        self.assertEqual(monitor.decode_boot_reset(row['flags']),'IWDG+PIN')
        self.assertEqual(monitor.decode_boot_reset(0x203),'UNKNOWN')
        self.assertEqual(monitor.decode_boot_reset((16|32)<<16),'POWER_ON+BROWN_OUT')
    def test_telemetry_crc_and_resync(self):
        values=[b'RLT1']+[0]*12+[0.0]*15+[0]*8+[0]*4+[0]*3
        raw=monitor.WIRE_V1.pack(*values);raw=raw[:-4]+struct.pack('<I',zlib.crc32(raw[:-4]))
        decoder=monitor.TelemetryDecoder()
        self.assertEqual(decoder.feed(b'x'+raw[:51]),[])
        rows=decoder.feed(raw[51:]+b'bad'+raw)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['sent_left'],0)
        bad=bytearray(raw);bad[80]^=1
        self.assertEqual(len(decoder.feed(bad+raw)),1)
if __name__=='__main__':unittest.main()
