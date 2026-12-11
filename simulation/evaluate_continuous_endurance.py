"""Long complete-C balance/command/recovery episodes, with every trace retained.

Checks late renewed oscillation and continuous motion after multiple disturbances
without an angle-based reset. No hardware interface is opened.
"""
import argparse,hashlib,json,ctypes
from pathlib import Path
import numpy as np
from evaluate_continuous import rolling_quality
from evaluate_impulse import PROFILES
from balance_bot.continuous_recovery import ContinuousSupportPlant
from balance_bot.firmware_eval import firmware_factory

SCHEDULE=[(0.,0.,0.),(16.,.8,0.),(36.,.65,1.2),(56.,0.,0.),(68.,-.6,-1.2),(84.,0.,1.2),(96.,1.,0.),(120.,0.,0.)]
FORCES=[(3.,.15,.6),(8.,.35,2.),(22.,.08,1.),(30.,.08,-1.),(43.,.10,.8),(59.,.15,-.6),(63.,.35,-2.),(75.,.08,-1.),(90.,.08,.5),(105.,.08,1.),(113.,.08,-1.)]
PROFILES={**PROFILES,'encoder_ripple':dict(rpm_relative_noise=.05,rpm_noise_correlation=.3,gyro_noise=.01),
          'encoder_ripple_lag':{**PROFILES['lag_gain'],**dict(rpm_relative_noise=.05,rpm_noise_correlation=-.2,gyro_noise=.01)}}

def neutral_windows():
    windows=[]
    for index,(begin,v,w) in enumerate(SCHEDULE):
        if v or w:continue
        end=SCHEDULE[index+1][0] if index+1<len(SCHEDULE) else 136.
        cursor=begin+3.
        for start,duration,_ in FORCES:
            if begin<=start<end:
                if start-cursor>=1.:windows.append((cursor,start))
                cursor=start+duration+3.
        if end-cursor>=1.:windows.append((cursor,end))
    return windows

def evaluate(policy,firmware,output,profiles,seeds,tuning=None,factory_override=None,verbose=True):
    output.mkdir(parents=True,exist_ok=False);meta=json.loads((policy/'run_config.json').read_text())
    make=lambda **kw:ContinuousSupportPlant(config=meta['environment'],controller=meta['controller'],**kw)
    factory=factory_override or firmware_factory(firmware,make,output/'backend',full_car=True)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(protocol='continuous_recovery_endurance_full_C_v1',seconds_per_episode=136.,hardware_tested=False,
        policy=str(policy),firmware=str(firmware),schedule=SCHEDULE,forces=FORCES,neutral_windows=neutral_windows(),
        uncertainty_profiles={name:PROFILES[name] for name in profiles},profiles_are_hypotheses=True,
        artifact_sha256={n:sha(policy/n) for n in ['policy.zip','vecnormalize.pkl','run_config.json']},
        firmware_sha256={str(p.relative_to(firmware)):sha(p) for p in (firmware/'User/RL').rglob('*') if p.is_file() and p.suffix in ('.c','.h')},
        evaluation_source_sha256={str(p):sha(p) for p in [Path(__file__),Path('evaluate_continuous.py'),Path('balance_bot/stability_lab.py')]},episodes=[])
    if tuning is not None:report['private_parameter_override']=list(tuning)
    for profile in profiles:
        for seed in seeds:
            env=factory(scene='flat',route='flat',randomize_commands=False,uncertainty=PROFILES[profile],max_episode_steps=68001)
            env.reset(seed=seed,options=dict(command=(0.,0.),pitch=.05 if seed%2 else -.05))
            if tuning is not None:
                assert hasattr(env.lib,'fw_tune');env.lib.fw_tune((ctypes.c_float*5)(*tuning))
            env.env.force_schedule=[dict(start=t,duration=d,force_n=f,height_m=.095) for t,d,f in FORCES]
            rows=[];failure=None;phase=0
            for step in range(68000):
                t=step*.002
                if phase+1<len(SCHEDULE) and t>=SCHEDULE[phase+1][0]:phase+=1;env.set_command(*SCHEDULE[phase][1:])
                _,_,end,tr,info=env.step(None);debug=env.deployment_debug();gyro=env.data.sensor('body_gyro').data.copy()
                rows.append([info['elapsed_seconds'],*env.data.qpos[:3],info['pitch'],info['roll'],info['tilt'],info['forward_velocity'],info['yaw_rate'],*gyro,info['body_contact'],*env.wheel_contacts(),*SCHEDULE[phase][1:],SCHEDULE[phase][0],*debug])
                if end or tr:failure=info.get('termination_reason');break
            a=np.asarray(rows);np.savez_compressed(output/f'{profile}_{seed}.npz',trace=a)
            settled=(a[:,0]-a[:,17])>1.5
            for start,duration,_ in FORCES:settled&=~((a[:,0]>=start)&(a[:,0]<start+duration+1.5))
            moving=settled&((abs(a[:,15])+abs(a[:,16]))>.01)
            ev=abs(a[:,7]-a[:,15]);ew=abs(a[:,8]-a[:,16]);tracking_v=float(ev[moving].mean()) if moving.any() else 1.;tracking_w=float(ew[moving].mean()) if moving.any() else 1.
            window_v=[];window_w=[]
            for i in range(0,len(a)-999,100):
                if moving[i:i+1000].all():window_v.append(float(ev[i:i+1000].mean()));window_w.append(float(ew[i:i+1000].mean()))
            continuous=[dict(begin=begin,end=end,**rolling_quality(a,0.,begin,end)) for begin,end in neutral_windows()]
            neutral_ok=all(q['success'] for q in continuous)
            tracking_ok=tracking_v<.08 and tracking_w<.15 and bool(window_v) and max(window_v)<.14 and max(window_w)<.25
            episode=dict(profile=profile,seed=seed,success=bool(failure is None and neutral_ok and tracking_ok),failure=failure,
                elapsed_s=float(a[-1,0]),max_tilt_deg=float(np.rad2deg(a[:,6].max())),total_body_contact_s=float(a[:,12].sum()*.002),
                max_policy_wheel_rad_s=float(abs(a[:,31:33]).max()),tracking_speed_mae=tracking_v,tracking_yaw_mae=tracking_w,
                worst_2s_tracking_speed_mae=max(window_v) if window_v else None,worst_2s_tracking_yaw_mae=max(window_w) if window_w else None,
                continuous_neutral_recovery=continuous,neutral_quality=neutral_ok,tracking_quality=bool(tracking_ok),
                inference_stopped=bool(failure and str(failure).startswith('firmware_fault')))
            env.close();report['episodes'].append(episode);report['summary']=dict(passed=sum(e['success'] for e in report['episodes']),episodes=len(report['episodes']))
            (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            if verbose:print(json.dumps(episode),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',type=Path,required=True);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profiles',nargs='+',choices=PROFILES,default=['nominal','lag_gain','cogging','mixed','weak_motor','encoder_ripple','encoder_ripple_lag']);p.add_argument('--seeds',type=int,nargs='+',default=[57331,57332])
    a=p.parse_args();evaluate(a.policy,a.firmware,a.output,a.profiles,a.seeds)
