#!/usr/bin/env python3
"""Compare full/lazy controller reset across modes, faults and poisoned old history; no hardware."""
import argparse,ctypes as c,json,math,os,random,re,subprocess,sys,tempfile
from pathlib import Path
class Calibration(c.Structure):
    _fields_=[('kt',c.c_float*2),('limit',c.c_float*2),('sign',c.c_int*2),('verified',c.c_int)]
class Sensors(c.Structure):
    _fields_=[('up',c.c_float*3),('gyro',c.c_float*3),('wheel',c.c_float*2),('force',c.c_float*3),('imu_time',c.c_uint32),('encoder_time',c.c_uint32)]
class Diagnostic(c.Structure):
    _fields_=[('action',c.c_float*2),('torque',c.c_float*2)]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sdk');p.add_argument('--steps',type=int,default=10000);p.add_argument('--report',type=Path);args=p.parse_args()
    root=Path(__file__).resolve().parents[1];old=root/'tests/reference/rl_controller_before_lazy_reset.c';new=root/'User/RL/rl_controller.c'
    names=re.findall(r'^(?:int|void|RLFault) (rl_\w+)\(',new.read_text(),re.M)
    # Compare the shared historical API; new nominal entry has dedicated tests.
    names=[n for n in names if re.search(r'^(?:int|void|RLFault) '+n+r'\(',old.read_text(),re.M)]
    flags=['cc','-std=c11','-O2','-fno-fast-math','-shared','-fPIC','-I'+str(root/'User/RL'),'-I'+str(root/'User/RL/generated')]
    if sys.platform=='darwin':flags+=['-isysroot',args.sdk or os.environ.get('SDKROOT') or subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip()]
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);sources=[]
        for tag,source in [('reference',old),('lazy',new)]:
            wrapper=td/(tag+'.c');defines=''.join('#define '+name+' '+tag+'_'+name+'\n' for name in names)
            extra='''
void TAG_poison(void){for(int i=0;i<DS_CAPACITY;i++)for(int j=0;j<DS_FRAME;j++)state.frames[i][j]=NAN;}
int TAG_history_finite(void){for(int i=0;i<DS_CAPACITY;i++)for(int j=0;j<DS_FRAME;j++)if(!isfinite(state.frames[i][j]))return 0;return 1;}
size_t TAG_state_bytes(void){return sizeof(state);}
size_t TAG_clear_bytes(void){return CLEAR_BYTES;}
'''.replace('TAG',tag).replace('CLEAR_BYTES','sizeof(state)' if tag=='reference' else 'offsetof(DeploymentStateC,frames)')
            wrapper.write_text(defines+'#include "'+str(source)+'"\n'+extra);sources.append(str(wrapper))
        libpath=td/'state_reset.so';subprocess.run(flags+sources+[str(root/'User/RL/rl_motion_dense.c'),str(root/'User/RL/rl_fast_math.c'),'-lm','-o',str(libpath)],check=True);lib=c.CDLL(str(libpath))
        api={}
        for tag in ['reference','lazy']:
            f={name:getattr(lib,tag+'_'+name) for name in names}
            f['rl_arm'].argtypes=[c.POINTER(Calibration),c.c_int]
            f['rl_tick'].argtypes=[c.c_uint32,c.POINTER(Sensors),c.POINTER(c.c_float),c.c_uint32,c.POINTER(c.c_int16)]
            f['rl_diagnostic_tick'].argtypes=[c.c_uint32,c.POINTER(Sensors),c.POINTER(c.c_float),c.c_uint32,c.POINTER(Diagnostic)]
            f['rl_record_sent_current'].argtypes=[c.POINTER(c.c_int16)]
            f['poison']=getattr(lib,tag+'_poison');f['finite']=getattr(lib,tag+'_history_finite')
            f['bytes']=getattr(lib,tag+'_clear_bytes');f['bytes'].restype=c.c_size_t;api[tag]=f
        rng=random.Random(20261103);now=0xffff0000;armed=False;mode=0;resets=0;faults=0;peak=0.;success=0
        # Synthetic calibration is ONLY used inside this software equivalence test.
        cal=Calibration((.05,.06),(.4,.3),(1,-1),1)
        for i in range(args.steps):
            now=(now+(7000 if i%173==172 else 2000))&0xffffffff
            if not armed or i%17==0:
                mode=(i//17)%2
                for f in api.values():
                    for _ in range(3):f['rl_reset']()
                    assert (f['rl_diagnostic_start']() if mode else f['rl_arm'](c.byref(cal),1))==1
                api['lazy']['poison']();resets+=1;armed=True
            angle=rng.uniform(-.2,.2);up=(-math.sin(angle),0,math.cos(angle));gyro=[rng.uniform(-.05,.05) for _ in range(3)];stamp=now
            if i%41==40:gyro[0]=math.nan
            if i%83==82:stamp=(now-7000)&0xffffffff
            sensor=Sensors(up,tuple(gyro),(rng.uniform(-10,10),rng.uniform(-10,10)),tuple(9.81*x for x in up),stamp,now)
            command=(c.c_float*2)(rng.uniform(-.25,.25),rng.uniform(-.8,.8));out=[]
            for f in api.values():
                if mode:
                    value=Diagnostic();ok=f['rl_diagnostic_tick'](now,c.byref(sensor),command,now,c.byref(value));values=list(value.action)+list(value.torque)
                else:
                    value=(c.c_int16*2)();ok=f['rl_tick'](now,c.byref(sensor),command,now,value);values=list(value)
                    if ok and i%3==0:f['rl_record_sent_current']((c.c_int16*2)(0,0))
                out.append((ok,f['rl_fault'](),values))
                if ok:assert f['finite'](),'old/poison history leaked into initialized observation'
            assert out[0][:2]==out[1][:2],out
            error=max(abs(a-b) for a,b in zip(out[0][2],out[1][2]));peak=max(peak,error);assert error<1e-7,out
            if not out[0][0]:armed=False;faults+=1
            else:success+=1
        report={'steps':args.steps,'successful_steps':success,'reset_sessions_with_three_reset_burst':resets,'fault_steps':faults,'max_output_error':peak,'history_poison_rejected_or_overwritten':True,'original_clear_bytes':api['reference']['bytes'](),'lazy_clear_bytes':api['lazy']['bytes'](),'hardware_executed':False}
    if args.report:args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
