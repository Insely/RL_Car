#!/usr/bin/env python3
"""Compare optimized actor with its retained original C predictor, including taper edges."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,default=20000)
    parser.add_argument('--sdk')
    parser.add_argument('--firmware',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report',type=Path)
    args=parser.parse_args();root=args.firmware.resolve()
    old=root/'tests/reference/actor_before_timing_fix.h';new=root/'User/RL/generated/actor.h'
    original=old.read_bytes();optimized=new.read_bytes();marker=b'static inline int actor_predict'
    assert original.split(marker)[0]==optimized.split(marker)[0], 'weights/normalization changed'
    text=original.decode()
    def constants(name):
        match=re.search(name+r'\[460\] = \{([^}]+)\}',text)
        return [float(x.rstrip('f')) for x in match[1].split(',')]
    mean=constants('ACTOR_MEAN');inv=constants('ACTOR_INV_STD')
    flags=['cc','-std=c11','-O2','-fno-fast-math','-shared','-fPIC']
    if sys.platform=='darwin':
        sdk=args.sdk or os.environ.get('SDKROOT') or subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip()
        flags+=['-isysroot',sdk]
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder);sources=[]
        for name,header in [('reference',old),('optimized',new)]:
            source=folder/(name+'.c')
            source.write_text('#include <math.h>\n#include \"'+str(root/'User/RL/rl_fast_math.h')+'\"\nstatic volatile unsigned calls;\n'
                'static float counted_tanh(float x){calls++;return tanhf(x);}\n'
                + ('#include \"'+str(root/'User/RL/rl_motion_dense.h')+'\"\n#define ACTOR_MOTION_DENSE0 rl_motion_dense0\nstatic float counted_motion(float x){calls++;return rl_fast_tanhf(x); }\n#define ACTOR_MOTION_TANHF counted_motion\n' if name=='optimized' else '') +
                '#define tanhf counted_tanh\n#include "'+str(header)+'"\n#undef tanhf\n'
                'int '+name+'_predict(const float*x,float*y,unsigned*n){calls=0;int ok=actor_predict(x,y);*n=calls;return ok;}\n')
            sources.append(str(source))
        libpath=folder/'parity.so';subprocess.run(flags+sources+[str(root/'User/RL/rl_motion_dense.c'),str(root/'User/RL/rl_fast_math.c'),'-lm','-o',str(libpath)],check=True)
        lib=ctypes.CDLL(str(libpath));ptr=ctypes.POINTER(ctypes.c_float)
        ref=lib.reference_predict;opt=lib.optimized_predict
        for fn in [ref,opt]:fn.argtypes=[ptr,ptr,ctypes.POINTER(ctypes.c_uint)]
        rng=random.Random(20261103);peak=0.;tested=0;invalid=0;skipped=0
        def compare(values):
            nonlocal peak,tested,invalid,skipped
            x=(ctypes.c_float*460)(*values);a=(ctypes.c_float*2)();b=(ctypes.c_float*2)();ca=ctypes.c_uint();cb=ctypes.c_uint()
            oa=ref(x,a,ctypes.byref(ca));ob=opt(x,b,ctypes.byref(cb));assert oa==ob,(oa,ob)
            if oa:
                error=max(abs(a[i]-b[i]) for i in range(2));peak=max(peak,error);assert error<2e-5,(error,a[:],b[:])
                if cb.value<ca.value:skipped+=1
            else:invalid+=1;assert a[:]==b[:]==[0.,0.]
            tested+=1;return ca.value,cb.value
        for i in range(args.samples):
            x=[mean[k]+rng.gauss(0,2)/inv[k] for k in range(460)]
            x[449]=[0.,.25,-.25,.3,-.3,.75,-.75,1.,-1.][i%9]
            x[455]=float((i//9)%2);x[459]=float((i//18)%2);compare(x)
        # Float-adjacent taper boundaries, both signs, recovery and freefall branches.
        boundaries={.0,.3,.75}
        taper_values=re.findall(r'fabsf\(requested\)-([0-9.]+)f\)/([0-9.]+)f',text)
        for low,width in taper_values:boundaries.update([float(low),float(low)+float(width)])
        for boundary in sorted(boundaries):
            bits=struct.unpack('<I',struct.pack('<f',boundary))[0]
            for delta in range(-16,17):
                if bits+delta<0:continue
                value=struct.unpack('<f',struct.pack('<I',bits+delta))[0]
                for sign in [-1,1]:
                    for recovery in [0,1]:
                        for air in [0,1]:
                            x=mean.copy();x[449]=sign*value;x[455]=recovery;x[459]=air;compare(x)
        # Very large finite observations and every-position nonfinite rejection.
        for value in [3.402823466e38,-3.402823466e38]:compare([value]*460)
        for k in range(460):
            for bad in [math.nan,math.inf,-math.inf]:
                x=mean.copy();x[k]=bad;compare(x)
        calls=[]
        for request in [0.,.25,-.25,1.]:
            x=mean.copy();x[449]=request;x[455]=0.;x[459]=0.
            if 'ACTOR_CONTACT_THRESHOLD' in text:x[452]=0.
            counts=compare(x)
            calls.append({'requested':request,'reference_tanh_calls':counts[0],'optimized_tanh_calls':counts[1]})
            if 'differential_correction' in text:
                low=float(taper_values[0][0]);expected=102 if abs(request)>low else 4
                assert counts==(expected,expected),counts
                continue
            if abs(request)<=.25:
                # v52 canonical export already skips a zero residual taper.
                extra=50 if 'ACTOR_MAN_W0' in text and abs(request)>1e-5 else 0
                hold_head='neutral?1:0' in text
                expected_reference=(102 if hold_head and abs(request)<1e-5 else (4 if 'if(taper>0.0f' in text else 101))+extra
                assert counts==(expected_reference,expected_reference if hold_head else 4+extra),counts
            else:
                full=151 if 'ACTOR_MAN_W0' in text else 101
                assert counts==(full,full),counts
    result={'samples':tested,'invalid_samples':invalid,'max_absolute_action_error':peak,
            'residual_skipped_cases':skipped,'tanh_call_checks':calls,
            'model_constants_sha256':hashlib.sha256(original.split(marker)[0]).hexdigest(),
            'constants_byte_identical':True,'hardware_executed':False}
    if args.report:args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
