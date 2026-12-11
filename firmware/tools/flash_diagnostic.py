#!/usr/bin/env python3
"""Flash the validated zero-output diagnostic build via CMSIS-DAP; --check-only accesses no hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

REQUIRED={'RL_OUTPUT_ENABLED':0,'RL_BENCH_ENABLED':0,'RL_DIAGNOSTIC_ENABLED':1,
          'RL_CALIBRATION_VERIFIED':0,'RL_SENSOR_CONTRACT_VERIFIED':0,
          'RL_TIMING_VERIFIED':0,'RL_VEHICLE_VERIFIED':0}
def validate_build(root,mode):
    config=(root/'User/RL/rl_config.h').read_text()
    if mode=='Debug':
        presets=json.loads((root/'CMakePresets.json').read_text())
        debug=next(c for c in presets['configurePresets'] if c['name']=='Debug')
        if debug.get('cacheVariables',{}).get('RL_FIRMWARE_PROFILE')=='remote':
            raise ValueError('Debug is powered remote firmware; use --build Release for zero-output diagnosis')
    for key,value in REQUIRED.items():
        match=re.search(r'^\s*#define\s+'+key+r'\s+([01])\s*(?:/\*.*)?$',config,re.MULTILINE)
        if not match or int(match[1])!=value:raise ValueError(f'{key} must equal {value} for this diagnostic flasher')
    report=json.loads((root/'VALIDATION.json').read_text())
    if report.get('output_enabled') or report.get('bench_enabled') or not report.get('diagnostic_enabled'):
        raise ValueError('validation report is not for the zero-output diagnostic build')
    key='debug_firmware_sha256' if mode=='Debug' else 'firmware_sha256'
    elf=root/f'build/RL_{mode}/RL_car.elf'
    if not elf.is_file() or hashlib.sha256(elf.read_bytes()).hexdigest()!=report.get(key,{}).get('RL_car.elf'):
        raise ValueError('ELF does not match VALIDATION.json; use the tested build or revalidate the new build')
    if any(c in str(elf) for c in '{}\r\n'):raise ValueError('unsupported characters in firmware path')
    return elf

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',choices=['Release','Debug'],default='Release')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    try:elf=validate_build(root,args.build)
    except (ValueError,OSError,KeyError) as exc:parser.error(str(exc))
    print(f'Validated: {elf}\nMotor output disabled; bench disabled; diagnostic available.',flush=True)
    if args.check_only:return
    openocd=shutil.which('openocd')
    if not openocd:parser.error('openocd is not installed or is not on PATH')
    # No shell and no GDB/telnet/Tcl listeners; only the explicit CMSIS-DAP target.
    command=[openocd,'-c','gdb_port disabled; tcl_port disabled; telnet_port disabled',
             '-f',str(root/'debug/openocd_dap.cfg'),'-c','adapter speed 1000',
             '-c',f'program {{{elf}}} verify reset exit']
    subprocess.run(command,cwd=root,check=True)
if __name__=='__main__':main()
