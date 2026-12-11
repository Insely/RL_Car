#!/usr/bin/env python3
"""Read-only acceptance check for a60s compiled-zero nominal shadow capture."""
import argparse,csv,hashlib,math,struct,zlib
from pathlib import Path
from rl_monitor import FIELDS,LEGACY_FIELDS,DIAGNOSTIC_FIELDS,WIRE_V2

def check_shadow(path):
    path=Path(path)
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)<14750:raise ValueError('need a complete60s shadow capture')
    floats=set(LEGACY_FIELDS[12:27]+DIAGNOSTIC_FIELDS[:4]);active=[]
    for r in rows:
        if int(r['protocol_version'])!=2:raise ValueError('RLT2 required')
        if not all(math.isfinite(float(r[k])) for k in floats):raise ValueError('nonfinite telemetry')
        raw=WIRE_V2.pack(b'RLT2',*[float(r[k]) if k in floats else int(r[k]) for k in FIELDS[:-1]])
        if zlib.crc32(raw[:-4])!=int(r['crc32']):raise ValueError('CSV CRC mismatch')
        flags=int(r['flags']);fault=int(r['fault'])
        if flags&8 or int(r['sent_left']) or int(r['sent_right']):raise ValueError('not compiled-zero shadow output')
        if not flags&1024 or flags&256:raise ValueError('wrong firmware/mode')
        if fault not in (0,100) or int(r['imu_status'])!=2 or int(r['imu_init_error']):raise ValueError('fault/IMU invalid')
        if flags&0xf0:raise ValueError('unexpected VERIFIED metadata for nominal test')
        if max(abs(int(r[k])) for k in ('predicted_left','predicted_right'))>1638:raise ValueError('prediction exceeds2A cap')
        if max(int(r[k]) for k in ('imu_age_us','left_age_us','right_age_us'))>=6000:raise ValueError('sensor age too high')
        if flags&2048:
            if fault!=0 or not flags&4:raise ValueError('inactive shadow marked active')
            active.append(r)
    for a,b in zip(rows,rows[1:]):
        dt=(int(b['time_us'])-int(a['time_us']))&0xffffffff
        ds=(int(b['sequence'])-int(a['sequence']))&0xffffffff
        if not 0<dt<10000 or ds!=1:raise ValueError('reset, timestamp gap or sequence gap')
    duration=((int(rows[-1]['time_us'])-int(rows[0]['time_us']))&0xffffffff)/1e6
    if duration<59 or not active:raise ValueError('capture too short or model never ran')
    active_s=((int(active[-1]['time_us'])-int(active[0]['time_us']))&0xffffffff)/1e6
    count=(int(active[-1]['inference_count'])-int(active[0]['inference_count']))&0xffffffff
    if active_s<58.5 or count<29000 or not 497<=count/active_s<=503:raise ValueError('shadow inference did not run continuously near500Hz')
    if int(rows[-1]['log_dropped'])!=int(rows[0]['log_dropped']):raise ValueError('board log drops')
    maximum=max(int(r['max_complete_loop_us']) for r in rows)
    stack=min(int(r['stack_words']) for r in rows)
    if maximum>=1800 or stack<512:raise ValueError('timing/stack margin insufficient')
    return dict(passed=True,source=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(rows),duration_s=duration,active_seconds=active_s,inference_hz=count/active_s,complete_peak_us=maximum,minimum_stack_words=stack,boundary_fraction={side:sum(abs(int(r['predicted_'+side]))==1638 for r in active)/len(active) for side in ('left','right')})

def main():
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);a=p.parse_args()
    try:report=check_shadow(a.csv)
    except (ValueError,KeyError,OSError) as e:p.error(str(e))
    print(json.dumps(report,indent=2));print('Shadow checks passed. This verifies the recorded zero-output test, not physical torque accuracy or balance readiness.')
if __name__=='__main__':main()
