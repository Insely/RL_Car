"""将完整 C 观测/actor/发送滤波接入同一组任务验收；只用于仿真。"""
import ctypes as c
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


class CActionPlaceholder:
    """任务验收的动作由 CEnv.step 计算，避免额外运行未使用的 Python actor。"""
    def __init__(self,space):self.observation_space=space
    def predict(self,observation,deterministic=True):
        return np.zeros((len(observation),2),dtype=np.float32),None


class CControllerEnv:
    def __init__(self,env,library):
        self.env=env;self.library=library
        self.memory=c.create_string_buffer(library.controller_size())
        self.had_tick=False

    def __getattr__(self,name):return getattr(self.env,name)

    @property
    def max_episode_steps(self):return self.env.max_episode_steps

    @max_episode_steps.setter
    def max_episode_steps(self,value):self.env.max_episode_steps=value

    def reset(self,**kwargs):
        self.library.controller_reset(self.memory);self.had_tick=False
        return self.env.reset(**kwargs)

    def step(self,_unused_python_action):
        raw=self.env._sensors()
        acceleration=raw[8:11] if len(raw)>8 else raw[:3]*9.81
        arrays=[np.asarray(value,dtype=np.float32) for value in
                (raw[:3],raw[3:6],raw[6:8],self.env.command,acceleration)]
        sent=np.zeros(2,dtype=np.float32);ptr=c.POINTER(c.c_float)
        ok=self.library.controller_tick(self.memory,*(value.ctypes.data_as(ptr) for value in arrays),
                                        int(self.had_tick),sent.ctypes.data_as(ptr))
        if not ok:raise RuntimeError('C controller rejected a simulation sensor sample')
        self.had_tick=True
        return self.env._step_sent_command(sent.astype(float))

    def deployment_phase(self):
        result=np.zeros(4,dtype=np.float32)
        self.library.controller_phase(self.memory,result.ctypes.data_as(c.POINTER(c.c_float)))
        return result


def c_controller_factory(directory,factory,build_directory=None):
    directory=Path(directory).resolve();folder=directory/'c_actor'
    report_path=folder/'parity.json'
    if not report_path.is_file():raise ValueError('Run export_actor.py before C-backend evaluation')
    report=json.loads(report_path.read_text())
    for root,field,names in ((directory,'artifact_hashes',('policy.zip','vecnormalize.pkl','run_config.json')),
                             (folder,'generated_hashes',('actor.h','controller_state.h'))):
        for name in names:
            if report.get(field,{}).get(name)!=hashlib.sha256((root/name).read_bytes()).hexdigest():
                raise ValueError(f'Stale or unverified C export: {name}; rerun export_actor.py')
    build=Path(build_directory).resolve() if build_directory is not None else folder
    build.mkdir(parents=True,exist_ok=True)
    source=build/'task_controller.c'
    source.write_text('#include "actor.h"\n#include "controller_state.h"\n'
        'size_t controller_size(void){return sizeof(DeploymentStateC);}\n'
        'void controller_phase(void*p,float*out){DeploymentStateC*s=p;out[0]=s->freefall;out[1]=s->recovery_ticks;out[2]=s->speed;out[3]=s->velocity_integral;}\n'
        'void controller_reset(void*p){ds_reset((DeploymentStateC*)p);}\n'
        'int controller_tick(void*p,const float*g,const float*w,const float*r,const float*t,const float*acc,int advance,float*sent){'
        'float o[ACTOR_OBSERVATION_DIM],a[2];'
        'return ds_control_tick((DeploymentStateC*)p,g,w,r,t,acc,advance,o)&&actor_predict(o,a)&&ds_motor_command((DeploymentStateC*)p,a,sent);}\n')
    compiler = shutil.which('cc')
    if compiler is None:
        raise RuntimeError('A local C compiler (cc) is required for C-backend evaluation')
    flags = ['-shared', '-fPIC', '-O2', '-I', str(folder)]
    if sys.platform == 'darwin':
        sdk = subprocess.check_output(['xcrun', '--sdk', 'macosx', '--show-sdk-path'], text=True).strip()
        flags += ['-isysroot', sdk]
    library_path = build / ('task_controller.dylib' if sys.platform == 'darwin' else 'task_controller.so')
    subprocess.run([compiler,*flags,str(source),'-lm','-o',str(library_path)],check=True)
    library=c.CDLL(str(library_path));ptr=c.POINTER(c.c_float)
    library.controller_size.restype=c.c_size_t;library.controller_reset.argtypes=[c.c_void_p]
    library.controller_phase.argtypes=[c.c_void_p,ptr]
    library.controller_tick.argtypes=[c.c_void_p,ptr,ptr,ptr,ptr,ptr,c.c_int,ptr]
    return lambda **kwargs:CControllerEnv(factory(**kwargs),library)
