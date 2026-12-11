"""Sensor-only v55 collision hold: progress priming and inertial corroboration."""
import numpy as np


class CollisionRecoverySupervisor:
    def __init__(self,config=None):
        self.enabled=(config or {}).get('enabled',True)
        self.backoff_enabled=(config or {}).get('backoff',False)
        self.contact_only=(config or {}).get('contact_only',False)
        self.contact_age_feature=(config or {}).get('contact_age_feature',False)
        self.impact_context = (config or {}).get('impact_context', False)
        self.impact_pitch_corroboration = (config or {}).get('impact_pitch_corroboration', False)
        self.impact_samples = np.zeros((3, 2))
        self.impact_pitch_rates = np.zeros(3)
        self.impact_pitch_change = 0.
        self.impact_index = 0
        self.upward_impact = False
        self.contact_age_ticks=0
        self.contact_progress=0.
        self.ticks=self.impact_ticks=self.terrain_ticks=self.progress_ticks=self.last_sign=0
        self.primed=False;self.hold=False;self.direction=self.yaw=self.request_average=self.speed_average=0.
        self.hold_events=0
        self.impact_memory_ticks=0
        self.air_evidence_ticks=0;self.impact_velocity=0.
        self.backoff_phase=self.backoff_ticks=self.backoff_ready=0
        self.backoff_distance=0.

    def contact_feature(self):
        return 1.+.002*min(1000,self.contact_age_ticks) if self.contact_age_feature else 1.

    @property
    def learned_hold(self):
        return self.hold and self.contact_only and (not self.impact_context or self.upward_impact)

    def record_impact_direction(self, up, acceleration, pitch_rate, direction, dt):
        forward = upward = 0.
        if acceleration is not None:
            unit_up = up / max(float(np.linalg.norm(up)), 1e-6)
            x = unit_up[0]
            if abs(x) <= .8:
                vertical = float(acceleration @ unit_up)
                longitudinal = (acceleration[0] - x * vertical) / np.sqrt(1. - x*x)
                forward = max(0., -direction * longitudinal) * dt
                upward = max(0., vertical - 9.81) * dt
        self.impact_samples[self.impact_index] = [forward, upward]
        self.impact_pitch_change = direction * (pitch_rate - self.impact_pitch_rates[self.impact_index])
        self.impact_pitch_rates[self.impact_index] = pitch_rate
        self.impact_index = (self.impact_index + 1) % 3

    def update(self,up,gyro,wheels,requested,freefall,recovering,dt,advance=True,acceleration=None):
        command=np.asarray(requested,dtype=float).copy()
        if not self.enabled:return command,False
        linear=0. if acceleration is None else float(acceleration[0]-9.81*up[0]/max(np.linalg.norm(up),1e-6))
        if advance:
            self.contact_age_ticks=min(1000,self.contact_age_ticks+1) if self.hold else 0
            self.terrain_ticks=max(0,self.terrain_ticks-1)
            low_g=freefall or (acceleration is not None and np.dot(acceleration,acceleration)<49.)
            self.air_evidence_ticks=self.air_evidence_ticks+1 if low_g else 0
            if recovering or self.air_evidence_ticks>=5:self.terrain_ticks=250
            self.request_average+=dt/(.15+dt)*(command[0]-self.request_average)
        excluded=freefall or recovering or self.terrain_ticks>0
        settled=abs(command[0]-self.request_average)<.04
        direction=1 if command[0]>=0 else -1
        speed=.03*(float(np.mean(wheels))+gyro[1]);deceleration=0.
        if advance:
            previous=self.speed_average;self.speed_average+=dt/(.01+dt)*(speed-self.speed_average)
            deceleration=(self.speed_average-previous)/dt
            if direction!=self.last_sign or abs(command[0])<.05:
                self.last_sign=direction;self.primed=False;self.progress_ticks=0
                self.impact_memory_ticks=0
                self.impact_velocity=0.
                if self.impact_context:
                    self.impact_samples.fill(0.)
                    self.impact_pitch_rates.fill(0.)
                    self.impact_index = 0
            if direction*speed>.15 and abs(command[0])>=.15:
                self.progress_ticks=min(75,self.progress_ticks+1)
                if self.progress_ticks>=75:self.primed=True
            elif not self.primed:self.progress_ticks=0
            if self.impact_context:
                self.record_impact_direction(up, acceleration, gyro[1], direction, dt)
            hit=acceleration is not None and (direction*acceleration[0]<-4. or np.dot(acceleration,acceleration)>144.)
            self.impact_memory_ticks=10 if hit else max(0,self.impact_memory_ticks-1)
            self.impact_velocity=.8*self.impact_velocity+max(0.,-direction*linear-4.)*dt
        if abs(command[0])<.05 or (self.hold and command[0]*self.direction<0):
            self.hold=False;self.ticks=0;self.yaw=0.
            self.backoff_phase=self.backoff_ticks=self.backoff_ready=0;self.backoff_distance=0.
        if advance and self.hold:
            self.yaw+=float(np.dot(up,gyro))*dt
            if abs(self.yaw)>=.5:self.hold=False;self.ticks=0;self.yaw=0.
        if advance and not self.hold:
            blocked=(self.primed and abs(command[0])>=.15 and abs(speed)<.10 and
                     -direction*up[0]>.466307658*up[2] and abs(gyro[1])<1. and settled and not excluded)
            self.ticks=self.ticks+1 if blocked else 0
            corroborated=self.impact_memory_ticks>0
            impact=(self.primed and corroborated and settled and abs(command[0])>=.15 and
                    direction*deceleration < -20. and direction*speed<abs(command[0])-.25 and not excluded)
            self.impact_ticks=self.impact_ticks+1 if impact else 0
            hard_impact=(self.primed and settled and abs(command[0])>=.15 and not excluded and
                         acceleration is not None and direction*linear<-12. and
                         -direction*acceleration[0]>1.5*abs(acceleration[2]) and self.impact_velocity>=.05)
            if self.ticks>=50 or self.impact_ticks>=2 or hard_impact:
                self.hold=True;self.direction=direction;self.yaw=0.;self.hold_events+=1
                self.contact_age_ticks=0
                self.backoff_phase=self.backoff_ticks=self.backoff_ready=0;self.backoff_distance=0.
                if self.impact_context:
                    h, v = self.impact_samples.sum(axis=0)
                    if self.impact_pitch_corroboration:
                        self.upward_impact = v >= .04 and h >= .04 and h <= 4.1*v and self.impact_pitch_change >= 1.
                    else:
                        self.upward_impact = v >= .04 and h >= .04 and h <= 2.25*v
                    self.contact_progress = 0.
        if self.learned_hold:
            # Causal contact memory, not a command veto. The trained policy sees
            # the event and can probe, climb or retreat while inference continues.
            if advance and not excluded and up[2]>.85:
                self.contact_progress+=max(0.,self.direction*speed)*dt
            if self.contact_progress+1e-6>=.12:
                self.hold=False;self.ticks=0;self.yaw=0.;self.contact_progress=0.
            return command,False
        if self.impact_context or not self.hold:self.contact_progress=0.
        if self.hold:
            command[0]=0.
            if self.backoff_enabled:
                if advance:
                    if self.backoff_phase==1 and (excluded or abs(up[0])>.363970234*up[2] or abs(gyro[1])>1.5):
                        self.backoff_phase=2
                    calm=abs(up[0])<.176326981*up[2] and abs(gyro[1])<.4 and abs(speed)<.15
                    if self.backoff_phase==0:
                        self.backoff_ready=self.backoff_ready+1 if calm and not excluded else 0
                        if self.backoff_ready>=50:self.backoff_phase=1
                    if self.backoff_phase==1:
                        self.backoff_ticks+=1
                        self.backoff_distance+=max(0.,-self.direction*speed)*dt
                        if self.backoff_ticks>=300 or self.backoff_distance>=.03:self.backoff_phase=2
                if self.backoff_phase==1 and not excluded:command[0]=-.15*self.direction
        return command,self.hold
