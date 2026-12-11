"""Continuous recovery training: attitude and terrain contact never end inference.

Only MuJoCo wheel-contact truth controls the training reset after sustained loss
of both wheels. Contact/route/slope labels are rewards, never actor observations.
The deployed observation remains the original 460 IMU/encoder/history values.
"""
from copy import deepcopy
from pathlib import Path
import mujoco
import numpy as np
from .stability_lab import StabilityLabEnv
from .mobility import MobilityDriveEnv
from .ridge_geometry import BEVELS_MM, HALF_DEPTH

MODEL=Path(__file__).parent/'assets/balance_bot_continuous.xml'
COURSES=['hold','straight','combo','turn','uphill','downhill','stairs_down','bumps','wall']
ACTUATOR_STRESS_FRACTION = .22
ACTUATOR_STRESS_GAINS = {'weak': (.55, .80), 'middle': (.90, 1.12), 'strong': (1.25, 1.68)}
SINGLE_RIDGE_FRACTION = .25
SINGLE_RIDGE_SECONDS = 9.

class WheelSupportFailure:
    def __init__(self,grace_s=1.2):self.grace_s=float(grace_s);self.absent_s=0.
    def update(self,wheel_contact,dt):
        self.absent_s=0. if any(wheel_contact) else self.absent_s+float(dt)
        return self.absent_s+1e-9>=self.grace_s

class ContinuousSupportPlant(StabilityLabEnv,MobilityDriveEnv):
    def __init__(self,control_rate_cost=0.,route_progress_reward=False,ridge_progress_reward=False,
                 bounded_recovery_cost=False,terrain_intent_reward=False,**kw):
        kw.setdefault('scene','terrain');kw.setdefault('max_episode_steps',15000)
        kw.setdefault('lab',{'hard_tilt_deg':179.9})
        kw.setdefault('mobility',{'supervisor':{'enabled':True,'mode':'v55','backoff':True},'bounded_wheel_speed':False})
        self.support_failure=WheelSupportFailure();self.support_time=None;self.support_failed=False
        self.wheel_support = [False, False]
        self.quiet_s=0.;self.contact_s=0.;self.episode_metrics={}
        self.control_rate_cost=float(control_rate_cost)
        self.route_progress_reward=bool(route_progress_reward)
        self.ridge_progress_reward = bool(ridge_progress_reward)
        self.bounded_recovery_cost = bool(bounded_recovery_cost)
        self.terrain_intent_reward = bool(terrain_intent_reward)
        self.route_origin=np.zeros(2);self.route_axis=np.array([1.,0.]);self.route_heading=0.
        super().__init__(**kw);self.distance_limit=float('inf');self.fall_tilt_deg=179.9
    def reset(self,**kw):
        self.support_failure=WheelSupportFailure();self.support_time=None;self.support_failed=False
        self.wheel_support = [False, False]
        self.quiet_s=0.;self.contact_s=0.;self.episode_metrics={}
        self.terrain_veto_s = 0.
        result=super().reset(**kw)
        self.route_origin=self.data.qpos[:2].copy()
        rotation=self.data.xmat[self.chassis_id].reshape(3,3)
        self.route_heading=float(np.arctan2(rotation[1,0],rotation[0,0]))
        self.route_axis=np.array([np.cos(self.route_heading),np.sin(self.route_heading)])
        self.ridge_credits = 0
        self.ridge_settled_s = 0.
        self.ridge_edges = np.empty(0)
        if self.ridge_progress_reward and self.course == 'bumps':
            ridges = [self.model.geom(f'continuous_bump_{i}') for i in range(12)]
            self.ridge_edges = np.sort([g.pos[0] + g.size[0] for g in ridges if abs(g.pos[1] + 15.) < 1.5])
        return result
    def wheel_contacts(self):
        # A tyre touching any static terrain surface remains a recovery chance.
        contact=[False,False]
        for c in self.data.contact:
            a,b=c.geom1,c.geom2
            if self.model.geom_bodyid[a]==0 and b in self._tyres:contact[self._tyres.index(b)]=True
            if self.model.geom_bodyid[b]==0 and a in self._tyres:contact[self._tyres.index(a)]=True
        return contact
    def _has_fallen(self,info):
        if self.support_time!=float(self.data.time):
            self.wheel_support = self.wheel_contacts()
            self.support_failed=self.support_failure.update(self.wheel_support,self.dt);self.support_time=float(self.data.time)
        return self.support_failed
    def _termination_penalty(self,reason):return 150.

    def _ridge_credit(self, info, gyro):
        if not self.ridge_progress_reward or not len(self.ridge_edges):
            return 0.
        rear_tyres = float(self.data.geom_xpos[self._tyres, 0].min()) - self.controller.radius
        cleared = int(np.searchsorted(self.ridge_edges, rear_tyres))
        settled = (cleared > self.ridge_credits and abs(self.data.qpos[1] + 15.) < .8
                   and all(self.wheel_support) and not info['body_contact']
                   and info['tilt'] < np.deg2rad(20.) and np.linalg.norm(gyro[:2]) < 1.2
                   and info['forward_velocity'] > .07)
        self.ridge_settled_s = self.ridge_settled_s + self.dt if settled else 0.
        if self.ridge_settled_s < .1 - 1e-9:
            return 0.
        bonus = 2. * (cleared - self.ridge_credits)
        self.ridge_credits = cleared
        self.ridge_settled_s = 0.
        return bonus

    def _reward(self,info,action,change):
        c=self.controller;gyro=self.data.sensor('body_gyro').data
        slope=float(info.get('surface_slope',0.));pitch_target=np.clip(.25*slope,-.12,.12)
        pitch=info['pitch']-pitch_target;roll=info['roll'];speed=info['forward_velocity']
        learned_contact=getattr(self.supervisor,'contact_only',False)
        wall_recovery=(getattr(self,'course',None)=='wall' and (info.get('obstacle_contact') or info.get('collision_recovery') or self.supervisor.hold))
        route_course=self.route_progress_reward and getattr(self,'course',None) in ('uphill','downhill','stairs_down','bumps')
        # Score the motion the operator still wants if a ridge or slope has
        # been mistaken for a wall. Keep the actor on its causal, gated input.
        terrain_veto = (self.terrain_intent_reward and route_course and self.supervisor.hold
                        and not getattr(self.supervisor, 'learned_hold', False)
                        and abs(self.outer[0]) > .15)
        self.terrain_veto_s += self.dt * terrain_veto
        forward_intent = self.outer[0] if terrain_veto else c.requested[0]
        desired=0. if learned_contact and wall_recovery else c.filtered[0]
        if terrain_veto:
            desired = forward_intent
        ev=speed-desired;ew=info['yaw_rate']-c.filtered[1]
        tilt=info['tilt'];priority=.1+.9*np.exp(-(tilt/.45)**4)
        r=(6.*np.exp(-2.*tilt*tilt)+1.5*info['grounded']
           -6.*min(pitch*pitch,6.)-10.*min(roll*roll,6.)
           -.25*min(float(np.square(gyro[:2]).sum()),400.)
           -priority*(28.*min(ev*ev,9.)+3.*min(ew*ew,25.))
           -.5*min(info['lateral_velocity']**2,9.)-.015*float(np.square(action).sum())
           -.025*float(np.square(change).sum()))
        # A momentary slope/tail contact has no event tax. Being stuck is costly.
        moving=abs(forward_intent)>.15 and not wall_recovery and (terrain_veto or learned_contact or not self.supervisor.hold)
        if moving and info['grounded']:
            direction=np.sign(forward_intent);progress=direction*speed
            if route_course:
                # Course advancement follows its initial direction. Body speed
                # alone also rewards driving away from the terrain after a spin.
                progress=direction*float(np.dot(self.data.qvel[:2],self.route_axis))
            r+=2.*np.clip(progress,-.5,abs(forward_intent))
            r-=3.*max(0.,.65*abs(desired)-progress)
        quiet=(info['grounded'] and not info['body_contact'] and abs(info['pitch'])<.05236
               and abs(info['roll'])<.05236 and np.linalg.norm(gyro[:2])<.15 and abs(ev)<.035 and abs(ew)<.15)
        self.quiet_s=self.quiet_s+self.dt if quiet else 0.
        r+=3.*min(1.,self.quiet_s)
        route_metrics={}
        if route_course:
            # Reward-only reference; no world coordinates enter the actor.
            # Integrate commanded yaw so intentional compound motion is allowed.
            self.route_heading+=float(c.filtered[1])*self.dt
            rotation=self.data.xmat[self.chassis_id].reshape(3,3)
            yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))
            heading_error=float(np.arctan2(np.sin(yaw-self.route_heading),np.cos(yaw-self.route_heading)))
            normal=np.array([-self.route_axis[1],self.route_axis[0]])
            lane_error=float(np.dot(self.data.qpos[:2]-self.route_origin,normal))
            # A deadband permits paired yaw pulses and balance corrections.
            # Reduce route pressure during large recovery manoeuvres.
            r-=priority*(2.*min(max(0.,abs(lane_error)-.4)**2,4.)+.75*min(heading_error**2,4.))
            x,y,z=self.data.qpos[:3]
            rough_goal = getattr(self, 'rough_goal_x', 5.2)
            arrived=((self.course=='bumps' and x>rough_goal and abs(lane_error)<.8 and abs(z-.03)<.03)
                     or (self.course=='stairs_down' and x<.65 and abs(lane_error)<.2 and abs(z-.03)<.03))
            # Arrival alone pays nothing. Keep moving quietly after touchdown;
            # collisions or a new wobble immediately remove this rate bonus.
            stable_arrival=bool(arrived and quiet and self.quiet_s>=.5)
            r+=6.*stable_arrival
            route_metrics=dict(route_lane_error_m=lane_error,route_heading_error_rad=heading_error,
                               route_arrived=bool(arrived),route_stable_arrival=stable_arrival)
        forcing=any(e['start']<=self.data.time<e['start']+e['duration'] for e in self.force_schedule)
        if not forcing and abs(forward_intent)<.01 and abs(c.requested[1])<.01:
            # Continuous damping, rather than rewarding a single quiet crossing.
            r-=25.*min(speed*speed,4.)+.6*min(float(gyro[1]**2),100.)
        self.contact_s=self.contact_s+self.dt if info['body_contact'] else 0.
        if self.contact_s>.4 and not (info.get('slope_contact') or info.get('tail_contact')):
            r-=2.*min(2.,self.contact_s)
        if info.get('tail_contact_s',0)>.2 and moving:r-=4.*max(0.,.7*abs(desired)-np.sign(desired)*speed)
        wheel_speed=float(abs(self.data.qvel[self.wheel_dofs]).max())
        r-=.002*max(0.,wheel_speed-80.)**2 # shaping only; never a termination
        r-=self.control_rate_cost*float(np.square(change/self.dt).sum())
        if self.bounded_recovery_cost and r < -16.:
            # With gamma .9997 and a 2 ms step, -20/s has a discounted
            # continuation cost of -133.3, below the magnitude of losing support.
            r = -16. + 4. * np.expm1((r + 16.) / 4.)
        self.episode_metrics={'quiet_s':self.quiet_s,'wheel_absent_s':self.support_failure.absent_s,**route_metrics}
        return float(np.clip(r,-300.,30.)*self.dt) + self._ridge_credit(info, gyro)
    def step(self,action):
        obs,r,end,tr,info=MobilityDriveEnv.step(self,action)
        if info.get('termination_reason')=='fallen':info['termination_reason']='both_wheels_unsupported'
        # The base environment calls surviving a time limit "success". With
        # continuous recovery, a stalled or tilted car can survive that horizon.
        # Do not feed that survival statistic to PPO's skill success-rate log.
        info['survived_horizon']=bool(info.pop('is_success',False))
        info.update(continuous_recovery=True,**self.episode_metrics)
        return obs,r,end,tr,info

class ContinuousTerrainCurriculum(ContinuousSupportPlant):
    def __init__(self,encoder_noise_curriculum=False,contact_focus=False,terrain_turn_curriculum=False,
                 flight_focus=False,ridge_curriculum=False,ridge_edge_curriculum=False,
                 actuator_stress_curriculum=False,single_ridge_practice=False,**kw):
        kw.setdefault('model_path',MODEL);kw.setdefault('randomize_commands',False);kw.setdefault('route','flat')
        self.training_steps=0;self.course='hold';self.schedule=[];self.schedule_index=0
        self.encoder_noise_curriculum=bool(encoder_noise_curriculum)
        self.contact_focus=bool(contact_focus)
        self.terrain_turn_curriculum=bool(terrain_turn_curriculum)
        self.flight_focus=bool(flight_focus)
        self.ridge_curriculum = bool(ridge_curriculum)
        self.ridge_edge_curriculum = bool(ridge_edge_curriculum)
        self.actuator_stress_curriculum = bool(actuator_stress_curriculum)
        self.single_ridge_practice = bool(single_ridge_practice)
        if self.single_ridge_practice and not self.ridge_curriculum:
            raise ValueError('Single-ridge practice requires ridge progress rewards')
        kw.setdefault('ridge_progress_reward', self.ridge_curriculum)
        super().__init__(**kw)
        self.normal_episode_steps = self.max_episode_steps
        self.geometry=(self.model.geom_pos.copy(),self.model.geom_size.copy(),self.model.geom_quat.copy())
        if self.ridge_edge_curriculum:
            lessons = [self.model.geom(f'lesson_bump_{bevel}_{i}').id for bevel in BEVELS_MM for i in range(12)]
            self.model.geom_contype[lessons] = 0
            self.model.geom_conaffinity[lessons] = 0
            self.ridge_collision = (self.model.geom_contype.copy(), self.model.geom_conaffinity.copy())
    def set_training_steps(self,steps):self.training_steps=int(steps)
    def reset(self,**kw):
        self.model.geom_pos[:]=self.geometry[0];self.model.geom_size[:]=self.geometry[1];self.model.geom_quat[:]=self.geometry[2];self._obstacle_id=None
        if self.ridge_edge_curriculum:
            self.model.geom_contype[:], self.model.geom_conaffinity[:] = self.ridge_collision
        if kw.get('seed') is not None:self.domain_rng=np.random.default_rng(kw['seed']+57000)
        rng=self.domain_rng;stage=min(2,self.training_steps//8388608)
        self.rough_lesson = ''
        self.ridge_edge_mm = 0
        self.single_ridge_height_m = 0.
        if self.single_ridge_practice:
            self.max_episode_steps = self.normal_episode_steps
        self.rough_goal_x = 5.2
        probabilities=([.35,.15,.15,.05,.06,.04,.10,.05,.05] if stage==0 else [.20,.10,.15,.08,.10,.08,.15,.10,.04])
        if self.contact_focus:probabilities=[.04,.04,.06,.02,.05,.04,.10,.40,.25]
        if self.flight_focus:probabilities=[.05,.05,.05,.025,.05,.025,.25,.40,.10]
        self.course=str(rng.choice(COURSES,p=probabilities));route=self.course if self.course in ('uphill','downhill','stairs_down') else 'flat';self.fixed_route=route
        options=dict(kw.get('options') or {});speed=float(rng.uniform(.25,1.));turn=0.
        if self.course in ('hold','turn'):speed=0.
        if self.course in ('straight','combo'):speed*=float(rng.choice([-1,1]))
        if self.course in ('combo','turn'):turn=float(rng.choice([-1,1])*rng.uniform(.3,1.5))
        options.update(route=route,command=(speed,turn),pitch=float(rng.uniform(-.10,.10)))
        if rng.random()<.12:options['pitch']=float(rng.choice([-1,1])*rng.uniform(.15,.35 if stage==0 else .7))
        if self.course in ('hold','straight','combo','turn'):options['spawn_offset']=(0.,-18.,0.)
        if self.course in ('uphill','downhill'):
            # The original17deg route plus wide10/17/24deg variants.
            g=self.model.geom('terrain_platform');left=float(g.pos[0]-g.size[0]);g.size[0]=3.1;g.pos[0]=left+3.1
            if rng.random()<.6:
                deg=int(rng.choice([10,17,24] if stage else [10,17]));y={10:-7.,17:-9.,24:-11.}[deg];h=1.35*np.tan(np.deg2rad(deg))
                if self.course=='uphill':options['spawn_offset']=(0.,y+.5,0.)
                else:options.update(spawn_offset=(.1,y+.5,0.),spawn_height=h+.0302)
        if self.course=='stairs_down':
            heights=[.03,.05,.08] if stage==0 else [.03,.05,.08,.10,.12,.20]
            h=float(rng.choice(heights));self.configure_steps(h);options['spawn_height']=2*h+.0302
            speed=float(rng.uniform(.3,1.));options['command']=(speed,0.)
        if self.course=='bumps':
            options['spawn_offset']=(0.,-10.,0.) # high-speed flat spawn is y=-5
            lesson = self.ridge_curriculum and rng.random() < .35
            practice = self.single_ridge_practice and rng.random() < SINGLE_RIDGE_FRACTION
            ridge_count = 1 if practice else (3 if lesson and rng.random() < .65 else 12)
            self.rough_lesson = 'short_high_ridges' if ridge_count == 3 else ('full_high_ridges' if lesson else 'mixed_ridges')
            if practice:
                self.rough_lesson = 'single_square_ridge'
                self.max_episode_steps = min(self.normal_episode_steps, round(SINGLE_RIDGE_SECONDS/self.dt))
                low_band = ((.008, .013), (.011, .016), (.014, .017))[stage]
                band = (.017, .019) if rng.random() < (.50, .65, .80)[stage] else low_band
                self.single_ridge_height_m = float(rng.uniform(*band))
                speed = float(rng.uniform(.40, .90))
                options['command'] = (speed, 0.)
            if not practice and self.ridge_edge_curriculum and lesson and rng.random() < (.50, .35, .20)[stage]:
                self.ridge_edge_mm = BEVELS_MM[1] if rng.random() < (.8, .6, .4)[stage] else BEVELS_MM[0]
            for i in range(12):
                g=self.model.geom(f'continuous_bump_{i}');h=float(rng.uniform(.002,.012 if stage==0 else .028));g.size[:]=[rng.uniform(.018,.06),rng.uniform(.4,1.),h/2];g.pos[2]=h/2;g.pos[1]=-15.+rng.uniform(-.06,.06)
                # Alternate single-wheel bumps as well as broad ridges.
                if i%3==1:g.size[1]=.055;g.pos[1]+=.08*float(rng.choice([-1,1]))
                if lesson:
                    height = rng.uniform(.015, .019) if i % 2 == 0 else rng.uniform(.006, .010)
                    g.size[2] = g.pos[2] = height / 2
                    g.pos[0] += rng.uniform(-.025, .025)
                if practice and i == 0:
                    g.pos[:] = [.60, -15., self.single_ridge_height_m/2]
                    g.size[:] = [HALF_DEPTH, 1., self.single_ridge_height_m/2]
                if i >= ridge_count:
                    g.pos[1] = 30.
                elif self.ridge_edge_mm:
                    mesh = self.model.geom(f'lesson_bump_{self.ridge_edge_mm}_{i}')
                    mesh.pos[:2] = g.pos[:2]
                    mesh.contype[0], mesh.conaffinity[0] = g.contype[0], g.conaffinity[0]
                    g.contype[0] = g.conaffinity[0] = 0
                    # Keep route progress based on the true mesh's far edge.
                    g.size[0] = HALF_DEPTH
            if ridge_count < 12:
                last = self.model.geom(f'continuous_bump_{ridge_count-1}')
                self.rough_goal_x = float(last.pos[0] + last.size[0] + .5)
        if self.course=='wall':
            self.configure_obstacle(.1);g=self.model.geom('terrain_step_1');g.size[:]=[.06,1.,.175];g.pos[2]=.175
        terrain_turn=0.;terrain_turn_period=1.5
        if self.terrain_turn_curriculum and self.course in ('bumps','uphill','downhill','stairs_down') and rng.random()<.6:
            terrain_turn=float(rng.choice([-1,1])*rng.uniform(.05,.2 if self.course=='bumps' else .12))
            terrain_turn_period=float(rng.uniform(1.,1.5))
            if self.course=='bumps':options['command']=(speed,terrain_turn)
        profile={}
        if rng.random()>.30:
            profile=dict(mass_range=[.9,1.1] if stage==0 else [.85,1.15],com_mm=[1,1,3] if stage==0 else [2,2,5],gain_range=[.85,1.2] if stage==0 else [.65,1.5],friction_range=[.65,1.15],action_delay_steps=int(rng.integers(3 if stage==0 else 5)),sensor_delay_steps=int(rng.integers(3)),motor_tau_s=float(rng.uniform(0,.008 if stage==0 else .015)),gravity_noise=.00175,gyro_noise=.005,wheel_noise=.0015,accel_noise_m_s2=.05)
            if rng.random()<.4:profile.update(wheel_coulomb_nm=float(rng.uniform(0,.003)),motor_deadband=float(rng.uniform(0,.03)),rotor_inertia_scale=float(rng.uniform(1,3)))
            if stage and rng.random()<.3:profile['ahrs_tau_s']=float(rng.uniform(.3,1.5))
            if stage and rng.random()<.35:profile['motor_no_load_rad_s']=float(rng.uniform(80.,220.))
        if self.encoder_noise_curriculum and rng.random()<.75:
            profile.update(rpm_relative_noise=float(rng.uniform(.03,.08)),rpm_noise_correlation=float(rng.uniform(-.4,.5)))
            profile['gyro_noise']=max(profile.get('gyro_noise',0.),float(rng.uniform(.005,.015)))
        self.actuator_stress = ''
        if self.actuator_stress_curriculum and rng.random() < ACTUATOR_STRESS_FRACTION:
            # Cross gain and response time independently. Include modest sample
            # skew without changing the firmware's stale-input protections.
            strength = str(rng.choice(tuple(ACTUATOR_STRESS_GAINS), p=[.25, .35, .40]))
            slow = rng.random() < .75
            profile.update(
                gain_range=ACTUATOR_STRESS_GAINS[strength],
                action_delay_steps=int(rng.integers(2, 5) if slow else rng.integers(2)),
                motor_tau_s=float(rng.uniform(.008, .016) if slow else rng.uniform(0., .006)),
                sensor_delay_steps=int(rng.integers(3)),
                accel_extra_delay_steps=int(rng.integers(2)),
                encoder_extra_delay_steps=int(rng.integers(2)),
            )
            self.actuator_stress = f'{strength}_{"lagged" if slow else "fast"}'
        options['uncertainty']=profile;self.force_schedule=[]
        if self.course in ('hold','straight','combo','turn','bumps') and self.rough_lesson not in ('short_high_ridges','single_square_ridge'):
            for t in [3.,10.,19.,26.]:
                f=float(rng.choice([-1,1])*rng.uniform(.3,2. if stage==0 else 3.));duration=float(rng.uniform(.06,.35))
                lateral=rng.random()<.2;self.force_schedule.append(dict(start=t,duration=duration,force_body=[0.,.5*f,0.] if lateral else [f,0.,0.],height_m=float(rng.uniform(.065,.11))))
        self.schedule=[];self.schedule_index=0
        if self.course in ('straight','combo','turn'):
            self.schedule=[(6.,0.,0.),(9.,speed,-turn),(15.,-speed,turn),(22.,0.,0.),(25.,speed,turn)]
        elif self.course=='wall':self.schedule=[(9.,0.,0.),(12.,-.5,0.),(18.,0.,1.),(22.,.5,0.)]
        elif self.course=='hold' and rng.random()<.25:self.schedule=[(8.,.6,0.),(13.,0.,0.),(20.,0.,1.2),(24.,0.,0.)]
        elif terrain_turn:
            if self.course=='bumps':self.schedule=[(k*terrain_turn_period,speed,(-1)**k*terrain_turn) for k in range(1,int(30./terrain_turn_period))]
            else:self.schedule=[(1.25,speed,terrain_turn),(2.5,speed,-terrain_turn),(3.75,speed,0.)]
        kw['options']=options;return super().reset(**kw)
    def step(self,action):
        if self.schedule_index<len(self.schedule) and self.data.time>=self.schedule[self.schedule_index][0]:
            _,v,w=self.schedule[self.schedule_index];self.set_command(v,w);self.schedule_index+=1
        obs,r,end,tr,info=super().step(action);info['course']=self.course
        if self.ridge_curriculum:
            info.update(rough_lesson=self.rough_lesson, ridge_credits=self.ridge_credits,
                        route_stable_arrival=bool(info.get('route_stable_arrival', False)))
        if self.terrain_intent_reward:
            info['terrain_veto_s'] = self.terrain_veto_s
        if self.ridge_edge_curriculum:
            info['ridge_edge_mm'] = self.ridge_edge_mm
        if self.actuator_stress_curriculum:
            info.update(actuator_stress=self.actuator_stress,
                        accel_extra_delay_steps=self.active_uncertainty.get('accel_extra_delay_steps', 0),
                        encoder_extra_delay_steps=self.active_uncertainty.get('encoder_extra_delay_steps', 0))
        if self.single_ridge_practice:
            info['single_ridge_height_mm'] = 1000*self.single_ridge_height_m
        return obs,r,end,tr,info
