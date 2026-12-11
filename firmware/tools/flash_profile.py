#!/usr/bin/env python3
"""Flash a tested shadow/trial/remote profile. --check-only never accesses hardware."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
from check_shadow_log import check_shadow

def validate(root,profile):
    v=json.loads((root/'VALIDATION.json').read_text());entry=v['profiles'][profile]
    expected={'shadow':'build/RL_Release/RL_car.elf','trial':'build/RL_Trial_Release/RL_car.elf','remote':'build/RL_Debug/RL_car.elf'}[profile]
    if entry['elf']!=expected or bool(entry['output_enabled'])!=(profile!='shadow') or entry['bench_enabled']:
        raise ValueError('wrong profile identity')
    if profile=='remote' and not entry.get('remote_enabled'):raise ValueError('remote profile identity missing')
    for name,digest in v['profile_source_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('source changed since validation: '+name)
    elf=root/expected
    if hashlib.sha256(elf.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('ELF differs from tested profile')
    if any(c in str(elf) for c in '{}\r\n'):raise ValueError('unsupported firmware path')
    return elf

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',required=True,choices=['shadow','trial','remote']);p.add_argument('--check-only',action='store_true')
    p.add_argument('--shadow-csv',type=Path);p.add_argument('--protected-ground-rig',action='store_true');p.add_argument('--independent-cutoff',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[1]
    try:
        elf=validate(root,a.profile)
        if a.profile=='trial':
            if not (a.shadow_csv and a.protected_ground_rig and a.independent_cutoff):raise ValueError('trial requires --shadow-csv, --protected-ground-rig and --independent-cutoff')
            report=check_shadow(a.shadow_csv);print('Shadow capture checks passed:',report['source'])
    except (ValueError,KeyError,OSError) as e:p.error(str(e))
    print('Validated:',a.profile,elf,flush=True)
    if a.check_only:return
    exe=shutil.which('openocd')
    if not exe:p.error('openocd not installed')
    try:
        subprocess.run([exe,'-c','gdb_port disabled; tcl_port disabled; telnet_port disabled','-f',str(root/'debug/openocd_dap.cfg'),'-c','adapter speed 1000','-c',f'program {{{elf}}} verify reset exit'],cwd=root,check=True)
    except subprocess.CalledProcessError as e:
        p.exit(1,f'OpenOCD failed (exit {e.returncode}); firmware download was not confirmed. Check DAPLink USB/SWD and close other debug sessions.\n')
if __name__=='__main__':main()
