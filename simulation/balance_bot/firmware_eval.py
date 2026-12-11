"""Offline physics adapter for the actual H723 controller, kernel and integer current path.

The library has global firmware state: use one environment at a time. No serial,
debug probe, board, motor or flashing interface is accessed.
"""
import ctypes as c
from pathlib import Path
import subprocess
import sys
import numpy as np


class Calibration(c.Structure):
    _fields_=[('kt',c.c_float*2),('limit',c.c_float*2),('sign',c.c_int*2),('verified',c.c_int)]


class Sensors(c.Structure):
    _fields_=[('up',c.c_float*3),('gyro',c.c_float*3),('wheel',c.c_float*2),
              ('force',c.c_float*3),('imu_time',c.c_uint32),('wheel_time',c.c_uint32)]


class FirmwareEnv:
    def __init__(self,env,lib,rates):
        self.env=env;self.lib=lib;self.rates=rates;self.target=np.zeros(2);self.outer=np.zeros(2)

    def __getattr__(self,key):return getattr(self.env,key)

    def reset(self,**kw):
        options=dict(kw.get('options') or {});self.target[:]=options.get('command',(0,0))
        options['command']=(0,0);kw['options']=options;self.outer[:]=0
        result=self.env.reset(**kw);self.lib.rl_reset()
        self.imu_age_us = self.encoder_age_us = 0
        if self.env.active_uncertainty.get('stamp_sensor_age'):
            common, encoder, accel = self.env.sensor_delays
            self.imu_age_us = round(max(common, accel) * self.env.dt * 1e6)
            self.encoder_age_us = round(encoder * self.env.dt * 1e6)
        self.calibration=Calibration((.015622389307,.015622389307),(8,8),(-1,1),0)
        assert self.lib.rl_arm_nominal_motion(c.byref(self.calibration))
        return result

    def set_command(self,forward,turn):
        self.target[:]=(forward,turn)
        return self.env.controller.observation()

    def deployment_phase(self):
        a=(c.c_float*4)();self.lib.fw_phase(a);return np.asarray(a,dtype=np.float32)

    def deployment_debug(self):
        a=(c.c_float*20)();self.lib.fw_debug(a);return np.asarray(a,dtype=np.float32)

    def step(self,_action):
        v,w=self.target;rate=self.rates[1] if abs(v)<abs(self.outer[0]) or v*self.outer[0]<0 else self.rates[0]
        self.outer+=np.clip(self.target-self.outer,-np.array([rate,self.rates[2]])*self.env.dt,np.array([rate,self.rates[2]])*self.env.dt)
        self.env.set_command(*self.outer)
        raw=self.env._sensors();now=(100000+round(self.env.data.time*1e6))&0xffffffff
        s=Sensors(tuple(raw[:3]),tuple(raw[3:6]),tuple(raw[6:8]),tuple(raw[8:11]),
                  (now-self.imu_age_us)&0xffffffff,(now-self.encoder_age_us)&0xffffffff)
        request=(c.c_float*2)(*self.outer);out=(c.c_int16*2)()
        ok=self.lib.rl_tick(now,c.byref(s),request,now,out)
        # The sign/current conversion exactly inverts the board's C620 command.
        sent=np.array(out,dtype=float)*20/16384*np.array(self.calibration.kt)*np.array(self.calibration.sign)/.12
        result=self.env._step_sent_command(sent)
        if not ok:
            obs,reward,_,truncated,info=result
            info['termination_reason']=f'firmware_fault_{self.lib.rl_fault()}'
            return obs,reward,True,truncated,info
        return result


def firmware_factory(directory,factory,build,full_car=False):
    directory=Path(directory).resolve();build=Path(build).resolve();build.mkdir(parents=True,exist_ok=True)
    rl=directory/'User/RL';source=build/'firmware_loop.c'
    wrapper='#include "'+str(rl/'rl_controller.c')+'"\n'
    wrapper+='void fw_phase(float*out){out[0]=state.freefall;out[1]=state.recovery_ticks;out[2]=state.speed;out[3]=state.velocity_integral;}\n'
    if full_car:
        wrapper+='#include "'+str(rl/'rl_car.c')+'"\nstatic RLCar fw_car;\n'
        wrapper+='''int fw_arm(const RLCalibration*c){RLCarConfig cfg={.output_enabled=1,.provisional_enabled=1,.remote_enabled=1};
          cfg.calibration=*c;rl_car_init(&fw_car,&cfg,1);RLCommand stop={0};rl_car_command(&fw_car,&stop);return 1;}
        int fw_tick(uint32_t now,const RLSensors*s,const float*r,uint32_t when,int16_t*out){
          RLCommand cmd={.flags=3,.time_us=when,.forward=r[0],.turn=r[1]};rl_car_command(&fw_car,&cmd);
          uint32_t times[2]={s->encoder_time_us,s->encoder_time_us};uint8_t temp[2]={25,25};
          rl_car_step(&fw_car,now,s,times,temp);rl_car_output_currents(&fw_car,fw_car.sent,out);
          return fw_car.armed&&fw_car.fault==0;}
        int fw_fault(void){return (int)fw_car.fault;}
        '''
    has_mobility='static MobilitySupervisor mobility;' in (rl/'rl_controller.c').read_text()
    wrapper+='''void fw_debug(float*out){
      out[0]=state.filtered[0];out[1]=state.filtered[1];out[2]=state.speed;
      out[3]=state.velocity_integral;out[4]=state.yaw_integral;out[5]=state.hold_active;
      out[6]=state.hold_active?state.odometry-state.hold_anchor:0;
      out[7]=state.last_command[0];out[8]=state.last_command[1];
      out[9]=last_policy_diagnostics.torque_nm[0]/ACTOR_TORQUE_SCALE_NM;
      out[10]=last_policy_diagnostics.torque_nm[1]/ACTOR_TORQUE_SCALE_NM;
      out[15]=state.freefall;out[16]=state.recovery_ticks;
    '''
    wrapper+=('out[11]=fw_car.fault;out[12]=fw_car.overspeed_active[0]+2*fw_car.overspeed_active[1];'
              'out[13]=fw_car.wheel_for_policy[0];out[14]=fw_car.wheel_for_policy[1];' if full_car else
              'out[11]=fault;out[12]=0;out[13]=out[14]=0;')
    wrapper+=('out[17]=mobility.hold;out[18]=mobility.events;' if has_mobility else 'out[17]=out[18]=0;')
    has_backoff=has_mobility and 'backoff_phase' in (rl/'mobility_supervisor.h').read_text()
    wrapper+=('out[19]=mobility.backoff_phase;}\n' if has_backoff else 'out[19]=0;}\n')
    if 'V55_TUNE' in (rl/'generated/actor.h').read_text():
        wrapper+='void fw_tune(const float*p){for(int i=0;i<5;i++)V55_TUNE[i]=p[i];}\n'
    source.write_text(wrapper)
    compiler_flags = ['cc', '-O2', '-shared', '-fPIC', '-fno-fast-math']
    if sys.platform == 'darwin':
        sdk = subprocess.check_output(['xcrun', '--sdk', 'macosx', '--show-sdk-path'], text=True).strip()
        compiler_flags += ['-isysroot', sdk]
    path = build / ('firmware_loop.dylib' if sys.platform == 'darwin' else 'firmware_loop.so')
    subprocess.run(compiler_flags+['-I'+str(rl),'-I'+str(rl/'generated'),
                    str(source),str(rl/'rl_motion_dense.c'),str(rl/'rl_fast_math.c'),'-lm','-o',str(path)],check=True)
    lib=c.CDLL(str(path));ptr=c.POINTER(c.c_float)
    if full_car:
        lib.rl_arm_nominal_motion=lib.fw_arm
        lib.rl_tick=lib.fw_tick
        lib.rl_fault=lib.fw_fault
    lib.rl_arm_nominal_motion.argtypes=[c.POINTER(Calibration)]
    lib.rl_tick.argtypes=[c.c_uint32,c.POINTER(Sensors),ptr,c.c_uint32,c.POINTER(c.c_int16)]
    lib.fw_phase.argtypes=[ptr]
    lib.fw_debug.argtypes=[ptr]
    if hasattr(lib,'fw_tune'):lib.fw_tune.argtypes=[ptr]
    import re
    text=(rl/'rl_config.h').read_text()
    rates=tuple(float(re.search(r'#define '+key+r' ([0-9.]+)f',text)[1]) for key in
                ('RL_REMOTE_ACCEL_M_S2','RL_REMOTE_BRAKE_M_S2','RL_REMOTE_TURN_ACCEL_RAD_S2'))
    return lambda **kw:FirmwareEnv(factory(**kw),lib,rates)
