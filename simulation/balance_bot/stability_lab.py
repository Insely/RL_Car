"""v55 identification/stress laboratory, independent of legacy environment behavior.

Unmeasured motor friction, inertia and AHRS parameters are explicitly hypotheses.
External forces act at a stated height; no ground truth is supplied to the actor.
"""
from copy import deepcopy
import mujoco
import numpy as np
from .proprio import ProprioDriveEnv
from .terrain_drive import TerrainDriveEnv


class StabilityLabEnv(ProprioDriveEnv):
    def __init__(self,*,lab=None,**kw):
        self.lab=deepcopy(lab or {})
        self.force_schedule=[]
        self._lab_sensor_time=None;self._estimated_up=None
        self._lab_nominal=None
        super().__init__(**kw)
        self._lab_nominal={name:getattr(self.model,name).copy() for name in
                           ('dof_damping','dof_armature','dof_frictionloss')}
        self.distance_limit=1000
        # A recovery envelope, not evidence that a given angle is recoverable.
        self.fall_tilt_deg=float(self.lab.get('hard_tilt_deg',65.))

    def reset(self,**kw):
        self._lab_sensor_time=None;self._estimated_up=None
        self._rpm_jitter=np.zeros(2)
        if self._lab_nominal:
            for name,value in self._lab_nominal.items():getattr(self.model,name)[:]=value
        result=super().reset(**kw)
        p=self.active_uncertainty
        for name,key in [('dof_damping','wheel_damping_scale'),('dof_armature','rotor_inertia_scale')]:
            getattr(self.model,name)[self.wheel_dofs]=self._lab_nominal[name][self.wheel_dofs]*float(p.get(key,1.))
        self.model.dof_frictionloss[self.wheel_dofs]=float(p.get('wheel_coulomb_nm',0.))
        qpos=self.data.qpos.copy();qvel=self.data.qvel.copy();time=float(self.data.time)
        mujoco.mj_setConst(self.model,self.data)
        self.data.qpos[:]=qpos;self.data.qvel[:]=qvel;self.data.time=time
        mujoco.mj_forward(self.model,self.data)
        return self._observation(),self._info()

    def _sensors(self):
        sample=super()._sensors()
        if self._lab_sensor_time!=float(self.data.time):
            p=self.active_uncertainty
            relative=float(p.get('rpm_relative_noise',0.))
            if relative:
                correlation=float(p.get('rpm_noise_correlation',0.))
                if not 0<=relative<=.3 or abs(correlation)>=1:raise ValueError('Invalid RPM-noise hypothesis')
                self._rpm_jitter=correlation*self._rpm_jitter+np.sqrt(1-correlation**2)*self.domain_rng.normal(size=2)
                sample[6:8]+=relative*np.maximum(1.,abs(sample[6:8]))*self._rpm_jitter
                sample[6:8]=np.rint(sample[6:8]*60/(2*np.pi))*(2*np.pi/60)
            tau=float(p.get('ahrs_tau_s',0.))
            if tau>0:
                if self._estimated_up is None:self._estimated_up=sample[:3].copy()
                else:
                    self._estimated_up-=np.cross(sample[3:6],self._estimated_up)*self.dt
                    self._estimated_up/=max(np.linalg.norm(self._estimated_up),1e-9)
                    force=sample[8:11];norm=float(np.linalg.norm(force))
                    # Acceleration correction is tested as a model uncertainty.
                    if norm>1e-6:
                        alpha=-np.expm1(-self.dt/tau)
                        if p.get('ahrs_acceleration_gate',False) and abs(norm-9.81)>1.96:alpha=0.
                        self._estimated_up+=(force/norm-self._estimated_up)*alpha
                        self._estimated_up/=max(np.linalg.norm(self._estimated_up),1e-9)
                sample[:3]=self._estimated_up
            bias=float(p.get('pitch_bias_rad',0.))
            if bias:
                co,si=np.cos(bias),np.sin(bias);x,y,z=sample[:3].copy()
                sample[:3]=[co*x-si*z,y,si*x+co*z]
            self._lab_sensor_time=float(self.data.time)
        return sample

    def _step_sent_command(self,command):
        self.action_queue.append(np.asarray(command).copy());delayed=self.action_queue.popleft()
        p=self.active_uncertainty;tau=p.get('motor_tau_s',0.)
        alpha=1. if tau==0 else -np.expm1(-self.dt/tau)
        self.motor_state+=alpha*(delayed-self.motor_state)
        applied=self.motor_state.copy()
        deadband=float(p.get('motor_deadband',0.))
        if deadband:
            applied=np.sign(applied)*np.maximum(0.,abs(applied)-deadband)/(1.-deadband)
        # Optional unmeasured actuator hypothesis: finite motoring authority at
        # high speed. Opposing/braking torque retains the current limit.
        no_load=float(p.get('motor_no_load_rad_s',float('inf')))
        if np.isfinite(no_load):
            if no_load<=0:raise ValueError('Invalid no-load speed hypothesis')
            wheel=self.data.qvel[self.wheel_dofs]
            available=np.clip(1.-abs(wheel)/no_load,0.,1.)
            applied=np.where(applied*wheel>0,applied*available,applied)
        self.data.xfrc_applied[self.chassis_id,:]=0.
        rotation=self.data.xmat[self.chassis_id].reshape(3,3)
        for event in self.force_schedule:
            if event['start']<=self.data.time<event['start']+event['duration']:
                body_force=np.asarray(event.get('force_body',[event.get('force_n',0.),0.,0.]),dtype=float)
                force=rotation@body_force
                r=rotation@(np.array([0.,0.,event.get('height_m',.095)])-self.model.body_ipos[self.chassis_id])
                self.data.xfrc_applied[self.chassis_id,:3]+=force
                self.data.xfrc_applied[self.chassis_id,3:]+=np.cross(r,force)
        return TerrainDriveEnv.step(self,applied)

    def _has_fallen(self,info):
        return bool(info['tilt']>=np.deg2rad(self.fall_tilt_deg) or self.data.qpos[2]<.005)
