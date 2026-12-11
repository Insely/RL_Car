"""Sensor-only blocked-motion supervisor and board-timed training environment.

No additional actor, no terrain/range input. Stop pushing a wall, retain balance,
and allow reverse or a measured pivot to release the hold.
"""
from copy import deepcopy
import numpy as np
from .recovery import RecoveryDriveEnv

SUPERVISOR = dict(enabled=True, speed_m_s=.10, pitch_deg=12., confirm_s=.08,
                  pivot_rad=.5, minimum_request=.15)


class MobilitySupervisor:
    def __init__(self,config=None):
        self.config={**SUPERVISOR,**(config or {})}
        self.ticks=0;self.hold=False;self.direction=0.;self.yaw=0.
        self.hold_events=0
        self.request_average=0.
        self.speed_average=0.;self.impact_ticks=0
        self.terrain_ticks=0

    def update(self,up,gyro,wheels,requested,freefall,recovering,dt,advance=True,acceleration=None):
        c=self.config
        command=np.asarray(requested,dtype=float).copy()
        if not c['enabled']:
            return command,False
        if advance:
            self.terrain_ticks=max(0,self.terrain_ticks-1)
            if freefall or recovering or (acceleration is not None and np.dot(acceleration,acceleration)<49.):
                self.terrain_ticks=250
        excluded=freefall or recovering or self.terrain_ticks>0
        if advance:
            self.request_average+=(dt/(.15+dt))*(command[0]-self.request_average)
        settled=abs(command[0]-self.request_average)<.04
        speed=.03*(float(np.mean(wheels))+gyro[1])
        deceleration=0.
        if advance:
            previous=self.speed_average
            self.speed_average+=(dt/(.01+dt))*(speed-self.speed_average)
            deceleration=(self.speed_average-previous)/dt
        release=abs(command[0])<.05 or (self.hold and command[0]*self.direction<0)
        if release:
            self.hold=False;self.ticks=0;self.yaw=0.
        if advance and self.hold:
            self.yaw+=float(np.dot(up,gyro))*dt
            if abs(self.yaw)>=c['pivot_rad']:
                self.hold=False;self.ticks=0;self.yaw=0.
        if advance and not self.hold:
            direction=float(np.sign(command[0]))
            leaning=-direction*up[0]>np.tan(np.deg2rad(c['pitch_deg']))*up[2]
            blocked=(abs(command[0])>=c['minimum_request'] and abs(speed)<c['speed_m_s']
                     and leaning and settled and not excluded)
            self.ticks=self.ticks+1 if blocked else 0
            impact=(settled and abs(command[0])>=c['minimum_request'] and direction*deceleration < -20.
                    and direction*speed<abs(command[0])-.25 and not excluded)
            self.impact_ticks=self.impact_ticks+1 if impact else 0
            if self.ticks>=round(c['confirm_s']/dt) or self.impact_ticks>=2:
                self.hold=True;self.direction=direction;self.yaw=0.;self.hold_events+=1
        if self.hold:
            command[0]=0.
        return command,self.hold


class FirmwareWheelMeasurement:
    """Match rl_wheel_measurement.h before the controller consumes wheel RPM."""

    def __init__(self):
        self.accepted = np.zeros(2, dtype=np.float32)
        self.pending = np.zeros(2, dtype=np.uint8)

    def update(self, wheels, initialize=False):
        wheels = np.asarray(wheels, dtype=np.float32)
        if not np.isfinite(wheels).all():
            raise ValueError('Invalid wheel measurement')
        normal = (abs(wheels) <= 60.) | (abs(wheels - self.accepted) <= 20.)
        self.pending += 1
        accept = normal | (self.pending >= 3) | initialize
        self.pending[accept] = 0
        self.accepted[accept] = wheels[accept]
        return self.accepted


class MobilityDriveEnv(RecoveryDriveEnv):
    def _new_supervisor(self):
        config=self.mobility_config.get('supervisor',{})
        if config.get('mode') in ('v55','v57_learned'):
            from .collision_recovery import CollisionRecoverySupervisor
            return CollisionRecoverySupervisor({**config,'contact_only':config.get('mode')=='v57_learned'})
        return MobilitySupervisor(config)

    def __init__(self,*,mobility=None,**kwargs):
        self.mobility_config=deepcopy(mobility or {})
        self.wheel_measurement = FirmwareWheelMeasurement() if self.mobility_config.get('firmware_wheel_measurement') else None
        self.supervisor=self._new_supervisor()
        self.user_request=np.zeros(2)
        self.outer=np.zeros(2)
        self._board_time=None
        self._snapshot_target=False
        super().__init__(**kwargs)

    def set_command(self,forward,turn):
        command=np.array([forward,turn],dtype=float)
        if not np.isfinite(command).all() or np.any(abs(command)>self.command_limits+1e-6):
            raise ValueError('Command outside trained limits')
        self.user_request[:]=command
        self._manual_command=True
        return self._observation()

    def reset(self,**kw):
        self.supervisor=self._new_supervisor()
        self.user_request[:]=0.;self.outer[:]=0.;self._board_time=None
        return super().reset(**kw)

    def _sensors(self):
        old_time=self.sensor_time
        sample=super()._sensors()
        if old_time!=self.data.time:
            bias=self.active_uncertainty.get('pitch_sensor_bias_rad',0.)
            if bias:
                co,si=np.cos(bias),np.sin(bias)
                x,y,z=sample[:3].copy()
                sample[:3]=[co*x-si*z,y,si*x+co*z]
        return sample

    def _observation(self):
        if not getattr(self,'_ready',False):
            return np.zeros(self.observation_space.shape,dtype=np.float32)
        raw=self._sensors()
        new=self._board_time!=float(self.data.time)
        if self.wheel_measurement is not None:
            if new:
                self.wheel_measurement.update(raw[6:8], initialize=self._board_time is None)
            raw = raw.copy()
            raw[6:8] = self.wheel_measurement.accepted
        if new:
            rate=self.controller.brake_rate if (abs(self.user_request[0])<abs(self.outer[0]) or self.user_request[0]*self.outer[0]<0) else self.controller.forward_rate
            rates=np.array([rate,self.controller.turn_rate])
            self.outer+=np.clip(self.user_request-self.outer,-rates*self.dt,rates*self.dt)
        advance=new and self._board_time is not None
        if advance:
            self.controller.update(raw[:3],raw[3:6],raw[6:8],advance=True,acceleration=raw[8:11])
        supervisor_config = self.mobility_config.get('supervisor', {})
        mode = supervisor_config.get('mode')
        impact_context = supervisor_config.get('impact_context', False)
        previously_holding = self.supervisor.hold
        if impact_context and self.supervisor.learned_hold:
            previously_holding = False
        previous_events=self.supervisor.hold_events
        force=raw[8:11]
        if mode in ('v55','v57_learned'):
            r=self.controller.imu_offset_from_com;gyro=raw[3:6]
            rotational=np.cross(self.controller.angular_acceleration,r)+gyro*float(gyro@r)-r*float(gyro@gyro)
            force=force-rotational
        effective,holding=self.supervisor.update(raw[:3],raw[3:6],raw[6:8],self.outer,
                  self.controller.freefall,self.controller.recovery_ticks>0,self.dt,advance=advance,acceleration=force)
        legacy_reset_each_tick = mode != 'v55' and not impact_context
        if holding and (legacy_reset_each_tick or not previously_holding):
            self.controller.filtered[0]=0.
            self.controller.velocity_integral=0.
            self.controller.integral_reference=0.
        learned_contact = mode == 'v57_learned'
        if learned_contact and (not impact_context or self.supervisor.learned_hold):
            if self.supervisor.hold_events!=previous_events:self.controller.velocity_integral=0.
            if self.supervisor.hold and abs(self.supervisor.speed_average)<.05:
                self.controller.velocity_integral*=np.exp(-2.*self.dt) if advance else 1.
        self.command[:]=effective
        obs=self.controller.control_tick(raw[:3],raw[3:6],raw[6:8],effective,
                        advance=False,acceleration=raw[8:11])
        if learned_contact and self.supervisor.learned_hold and abs(effective[0])>=.05:
            # This channel is otherwise always0 while moving. Neutral parking
            # keeps its original meaning; no dimensions or hidden layers added.
            obs[-23+15]=self.supervisor.contact_feature()
        self._board_time=float(self.data.time)
        self.controller_time=float(self.data.time)
        return obs

    def step(self,action):
        sent=self.controller.motor_command(action)
        if self.mobility_config.get('bounded_wheel_speed',False):
            wheels=self._sensors()[6:8]
            direction=np.sign(wheels)
            cap=np.maximum(-.5,(55.-abs(wheels))*.08)
            mask=(abs(wheels)>50.)&(direction*sent>cap)
            sent=np.where(mask,direction*cap,sent)
        # Same nominal Kt/current ceiling, integer C620 mapping and sent history.
        kt=.015622389307
        units=np.floor(min(8.,.12/kt)*16384/20)
        current=np.rint(np.clip(sent*.12/kt*16384/20,-units,units))
        sent=current*(20/16384)*kt/.12
        self.controller.last_command[:]=sent
        return self._step_sent_command(sent)

    def _info(self):
        info=super()._info()
        info.update(user_forward=float(self.user_request[0]),user_turn=float(self.user_request[1]),
                    collision_hold=self.supervisor.hold,collision_hold_events=self.supervisor.hold_events)
        return info

    def _reward(self,info,action,change):
        c=self.controller;gyro=self.data.sensor('body_gyro').data
        speed=info['forward_velocity'];error=speed-c.filtered[0]
        reward=(3.+2*np.exp(-error**2/.04)+np.exp(-(info['yaw_rate']-c.filtered[1])**2/.25)
                -8*info['tilt']**2-.18*float(np.square(gyro[:2]).sum())
                -2*info['lateral_velocity']**2-.02*np.square(action).sum()-.03*np.square(change).sum())
        if abs(c.requested[0])<.03 and abs(c.requested[1])<.03:
            reward-=6*speed**2
            if c.hold_anchor is not None:
                reward-=80*(c.odometry-c.hold_anchor)**2
        if info['recovering']:
            reward-=4*info['body_contact']+.25*np.square(gyro[:2]).sum()
        return float(reward*self.dt)
