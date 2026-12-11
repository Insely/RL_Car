"""v55 push/release benchmark: damping,settling and continuous-motion robustness."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from balance_bot.stability_lab import StabilityLabEnv
from balance_bot.firmware_eval import firmware_factory

PROFILES={
 'nominal':{},
 'lag_gain':{'gain_range':[1.35,1.65],'action_delay_steps':3,'sensor_delay_steps':2,'motor_tau_s':.012},
 'weak_motor':{'gain_range':[.55,.75],'action_delay_steps':2,'sensor_delay_steps':1,'motor_tau_s':.008},
 'cogging':{'wheel_coulomb_nm':.003,'wheel_damping_scale':.5,'rotor_inertia_scale':3.,'motor_deadband':.025,
            'action_delay_steps':2,'sensor_delay_steps':1,'motor_tau_s':.008},
 'ahrs':{'ahrs_tau_s':.35,'action_delay_steps':2,'sensor_delay_steps':1,'motor_tau_s':.006},
 'mixed':{'mass_range':[.85,1.15],'com_mm':[2,2,5],'gain_range':[.8,1.3],'wheel_coulomb_nm':.0015,
          'rotor_inertia_scale':2.,'action_delay_steps':3,'sensor_delay_steps':2,'motor_tau_s':.01,
          'ahrs_tau_s':.7,'gravity_noise':.00175,'gyro_noise':.005,'wheel_noise':.0015}}

CASES={
 'mild_hold':{'command':(0.,0.),'forces':[(3.,.15,.6),(10.,.15,-.6)]},
 'mild_moving':{'command':(.6,0.),'forces':[(3.,.08,.8),(10.,.08,-.8)]},
 'tracking':{'command':(.8,0.),'forces':[],'commands':[(5.,-.8,0.),(10.,.8,0.),(15.,-.8,0.)]},
 'push_hold':{'command':(0.,0.),'forces':[(3.,.35,2.),(10.,.35,-2.)]},
 'sustained_hold':{'command':(0.,0.),'forces':[(3.,1.,2.),(12.,1.,-2.)]},
 'strong_hold':{'command':(0.,0.),'forces':[(3.,.25,5.),(10.,.25,-5.)]},
 'moving_push':{'command':(.6,0.),'forces':[(3.,.25,2.),(10.,.25,-2.)]},
 'moving_small':{'command':(.8,0.),'forces':[(4.,.08,1.),(8.,.08,-1.),(12.,.08,1.)]},
}


def evaluate(policy,firmware,output,seeds,profiles,cases,seconds=22.,tuning=None,factory=None,verbose=True,save_traces=True):
    output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((policy/'run_config.json').read_text())
    base=lambda **kw:StabilityLabEnv(config=meta['environment'],controller=meta['controller'],**kw)
    if factory is None:factory=firmware_factory(firmware,base,output/'backend',full_car=True)
    episodes=[]
    for profile in profiles:
        for case in cases:
            for seed in seeds:
                config=CASES[case];events=[dict(start=t,duration=d,force_n=f,height_m=.095) for t,d,f in config['forces']]
                env=factory(scene='flat',route='flat',randomize_commands=False,uncertainty=PROFILES[profile],max_episode_steps=round(seconds/.002)+1)
                if tuning is not None:
                    import ctypes
                    env.lib.fw_tune((ctypes.c_float*5)(*tuning))
                env.env.force_schedule=events
                env.reset(seed=seed,options={'command':config['command'],'pitch':.02 if seed%2 else -.02})
                rows=[];failure=None;target_v,target_w=config['command'];last_switch=0.;switch_index=0
                for step in range(round(seconds/env.dt)):
                    schedule=config.get('commands',[])
                    if switch_index<len(schedule) and step*env.dt>=schedule[switch_index][0]:
                        last_switch,target_v,target_w=schedule[switch_index];env.set_command(target_v,target_w);switch_index+=1
                    _,_,ended,truncated,info=env.step(None)
                    debug=env.deployment_debug()
                    rows.append([info['elapsed_seconds'],*env.data.qpos[:3],info['pitch'],info['roll'],info['tilt'],
                                 info['forward_velocity'],info['yaw_rate'],*env.data.sensor('body_gyro').data,
                                 *env.data.qvel[env.wheel_dofs],info['body_contact'],*debug,target_v,target_w,last_switch])
                    if ended or truncated:
                        failure=info['termination_reason'];break
                data=np.asarray(rows);dt=env.dt
                recoveries=[]
                target=config['command'][0]
                for event in events:
                    release=event['start']+event['duration']
                    following=[e['start'] for e in events if e['start']>release]
                    window=data[(data[:,0]>=release)&(data[:,0]<(min(following) if following else seconds))]
                    if len(window)<round(1./dt):
                        recoveries.append({'release_s':release,'settling_s':None,'late_pitch_range_deg':None,'decay_ratio':None});continue
                    energy=np.sqrt(window[:,4]**2+(.15*window[:,10])**2+(.3*(window[:,7]-target))**2)
                    early=float(np.max(energy[:round(1./dt)]))
                    late=window[-round(2./dt):]
                    late_energy=np.sqrt(late[:,4]**2+(.15*late[:,10])**2+(.3*(late[:,7]-target))**2)
                    settled=(abs(window[:,4])<np.deg2rad(3))&(abs(window[:,5])<np.deg2rad(3))&(abs(window[:,10])<.15)&(abs(window[:,7]-target)<.035)
                    hold=round(1./dt)
                    indices=np.flatnonzero(np.convolve(settled.astype(int),np.ones(hold,dtype=int),'valid')==hold)
                    recoveries.append({'release_s':release,'settling_s':float(window[indices[0],0]-release) if len(indices) else None,
                                       'late_pitch_range_deg':float(np.rad2deg(np.ptp(late[:,4]))),
                                       'late_speed_mae':float(abs(late[:,7]-target).mean()),
                                       'decay_ratio':float(np.max(late_energy)/max(early,1e-4))})
                success=bool(failure is None and all(r['settling_s'] is not None and r['settling_s']<3.
                                  and r['late_pitch_range_deg']<1. and r.get('late_speed_mae',1)<.025 for r in recoveries))
                steady=data[data[:,0]-data[:,37]>1.5]
                tracking_mae=float(abs(steady[:,7]-steady[:,35]).mean()) if len(steady) else 1.
                if config.get('commands'):success=bool(failure is None and tracking_mae<.08 and np.rad2deg(data[:,6].max())<35.)
                row={'profile':profile,'case':case,'seed':seed,'success':success,'failure':failure,
                     'max_tilt_deg':float(np.rad2deg(data[:,6].max())),
                     'elapsed_s':float(data[-1,0]),'recoveries':recoveries,
                     'soft_output_intervention_s':float(np.any(abs(data[:,22:24]-data[:,24:26])>.03,axis=1).sum()*dt),
                     'overspeed_pending_s':float((data[:,27]>0).sum()*dt),
                     'max_wheel_rad_s':float(abs(data[:,12:14]).max()),'body_contact_s':float(data[:,14].sum()*dt)}
                row['supervisor_events']=float(data[:,33].max())
                row['tracking_speed_mae']=tracking_mae
                episodes.append(row)
                if verbose:print(json.dumps(row),flush=True)
                if save_traces:np.savetxt(output/f'{case}_{profile}_{seed}.csv',data,delimiter=',',comments='',header=
                    'time,x,y,z,pitch,roll,tilt,speed,yaw,gyro_x,gyro_y,gyro_z,wheel_left,wheel_right,body_contact,'
                    'filtered_v,filtered_w,estimated_speed,velocity_integral,yaw_integral,hold_active,hold_position_error,'
                    'sent_left,sent_right,prelimit_left,prelimit_right,fault,overspeed_mask,policy_wheel_left,policy_wheel_right,freefall,recovery_ticks,supervisor_hold,supervisor_events,reserved,request_v,request_w,last_switch')
                env.close()
                report={'policy':str(policy),'firmware':str(firmware),'protocol':'push_release_v1','seconds':seconds,'tuning':tuning,
                        'profiles_are_unmeasured_hypotheses':True,'episodes':episodes,
                        'summary':{'passed':sum(e['success'] for e in episodes),'episodes':len(episodes)},
                        'artifact_hashes':{f:hashlib.sha256((policy/f).read_bytes()).hexdigest() for f in ['policy.zip','vecnormalize.pkl','run_config.json']}}
                report['firmware_hashes']={str(f.relative_to(firmware)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (firmware/'User/RL').rglob('*') if f.is_file() and f.suffix in ('.c','.h')}
                report['benchmark_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),Path('balance_bot/stability_lab.py'),Path('balance_bot/firmware_eval.py')]}
                (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',type=Path,required=True);p.add_argument('--firmware',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[55800])
    p.add_argument('--profiles',nargs='+',choices=PROFILES,default=['nominal','lag_gain','cogging','ahrs'])
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES));p.add_argument('--seconds',type=float,default=22.)
    p.add_argument('--tuning',type=float,nargs=5)
    a=p.parse_args();evaluate(a.policy,a.firmware,a.output,a.seeds,a.profiles,a.cases,a.seconds,a.tuning)
