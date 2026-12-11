"""Complete-C multi-terrain recovery gate without an angle-based failure shortcut."""
import argparse,hashlib,json,ctypes
from pathlib import Path
import numpy as np
from balance_bot.continuous_recovery import ContinuousSupportPlant,MODEL
from balance_bot.firmware_eval import firmware_factory
from evaluate_impulse import PROFILES
from balance_bot.terrain_benchmark import terrain_goal_reached

CASES={
 'hold':dict(course='hold',v=0.,w=0.),
 'push':dict(course='push',v=0.,w=0.,forces=[(3.,.35,2.),(10.,.35,-2.)]),
 'mild_push':dict(course='push',v=0.,w=0.,forces=[(3.,.15,.6),(10.,.15,-.6)]),
 'moving_push':dict(course='straight',v=.8,w=0.,forces=[(4.,.08,1.),(10.,.08,-1.)]),
 'straight':dict(course='straight',v=1.,w=0.),'combo':dict(course='combo',v=.8,w=1.5),'turn':dict(course='turn',v=0.,w=1.5),
 'stop_go':dict(course='switching',v=0.,w=0.,seconds=32.,schedule=[(6.,.8,0.),(12.,0.,0.),(17.,0.,1.5),(21.,0.,0.),(26.,-.8,0.)],forces=[(3.,.15,.6),(14.,.15,-.6)]),
 'uphill_slow':dict(course='uphill',v=.4,w=0.),'uphill_fast':dict(course='uphill',v=1.,w=0.),
 'downhill':dict(course='downhill',v=.6,w=0.),
 'incline10':dict(course='incline',v=.6,w=0.,degree=10),'incline24':dict(course='incline',v=.6,w=0.,degree=24),
 'wall_slow':dict(course='wall',v=.4,w=0.),'wall_fast':dict(course='wall',v=1.,w=0.),
 'bumps':dict(course='bumps',v=.6,w=0.),'bumps_combo':dict(course='bumps',v=.6,w=.15),
 'stairs_5cm':dict(course='stairs_down',v=.4,w=0.,height=.05),
 'stairs_10cm_slow':dict(course='stairs_down',v=.4,w=0.,height=.1),
 'stairs_10cm_fast':dict(course='stairs_down',v=.6,w=0.,height=.1),
 'stairs_20cm':dict(course='stairs_down',v=.6,w=0.,height=.2),
}
QUICK=['hold','push','straight','combo','uphill_slow','stairs_10cm_slow']
STANDARD_CASES=tuple(CASES)
CASES['downhill_fast']=dict(course='downhill',v=1.,w=0.)

def rolling_quality(data,target,begin,end):
 a=data[(data[:,0]>=begin)&(data[:,0]<end)]
 if len(a)<500:return dict(success=False,pitch_range_deg=None,speed_mae=None)
 ranges=[];speeds=[]
 for k in range(0,len(a)-499,100):
  w=a[k:min(k+1000,len(a))]
  if len(w)<500:break
  ranges.append(float(np.rad2deg(np.ptp(w[:,4]))));speeds.append(float(abs(w[:,7]-target).mean()))
 return dict(success=bool(max(ranges)<1. and max(speeds)<.025),pitch_range_deg=max(ranges),speed_mae=max(speeds))

def evaluate(policy,firmware,output,profiles,seeds,cases,save_traces=False,tuning=None,factory_override=None,verbose=True,bmi088_adc=False,profile_settings=None):
 if bmi088_adc and factory_override is not None:
  raise ValueError('The BMI088 option requires the standard simulation plant')
 output.mkdir(parents=True,exist_ok=False);meta=json.loads((policy/'run_config.json').read_text());factory=factory_override or firmware_factory(firmware,lambda **kw:ContinuousSupportPlant(config=meta['environment'],controller=meta['controller'],bmi088_adc=bmi088_adc,**kw),output/'backend',full_car=True);episodes=[]
 settings=PROFILES if profile_settings is None else profile_settings
 hashes={str(p.relative_to(firmware)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (firmware/'User/RL').rglob('*') if p.is_file() and p.suffix in ('.h','.c')}
 for profile in profiles:
  for name in cases:
   spec=CASES[name];course=spec['course'];v,w=spec['v'],spec['w']
   for seed in seeds:
    env=factory(scene='terrain',model_path=MODEL,route=course if course in ('uphill','downhill','stairs_down') else 'flat',randomize_commands=False,uncertainty=settings[profile],max_episode_steps=17001)
    options=dict(command=(v,w),pitch=.05 if seed%2 else -.05)
    if course in ('hold','push','straight','combo','turn','switching'):options['spawn_offset']=(0.,-18.,0.)
    if course in ('uphill','downhill'):
     g=env.model.geom('terrain_platform');left=g.pos[0]-g.size[0];g.size[0]=3.1;g.pos[0]=left+3.1
    if course=='incline':options['spawn_offset']=(0.,{10:-7.,24:-11.}[spec['degree']]+5.,0.)
    if course=='stairs_down':env.configure_steps(spec['height']);options['spawn_height']=2*spec['height']+.0302
    if course=='wall':
     env.configure_obstacle(.1);g=env.model.geom('terrain_step_1');g.size[:]=[.06,1.,.175];g.pos[2]=.175
    if course=='bumps':
     options['spawn_offset']=(0.,-10.,0.)
     for i in range(12):
      g=env.model.geom(f'continuous_bump_{i}');h=.008 if i%2 else .018;g.size[2]=h/2;g.pos[2]=h/2
      if i%3==1:g.size[1]=.055;g.pos[1]=-15.+(.08 if i%2 else -.08)
    env.reset(seed=seed,options=options)
    if tuning is not None:
     assert len(tuning)==5 and hasattr(env.lib,'fw_tune')
     env.lib.fw_tune((ctypes.c_float*5)(*tuning))
    env.env.force_schedule=[dict(start=t,duration=d,force_n=f,height_m=.095) for t,d,f in spec.get('forces',[])]
    rows=[];failure=None;event=None;quiet_s=0.;last_switch=0.;schedule_index=0;vx,wx=v,w;duration=spec.get('seconds',22.)
    travel_budget=round(duration/.002)
    for step in range(travel_budget+2002):
     # Arrival keeps its original deadline. A late arrival still receives its
     # full4s settling observation instead of being cut off by that deadline.
     if step>=travel_budget and event is None:break
     t=step*.002;schedule=spec.get('schedule',[])
     if schedule_index<len(schedule) and t>=schedule[schedule_index][0]:last_switch,vx,wx=schedule[schedule_index];env.set_command(vx,wx);schedule_index+=1
     elif name=='bumps_combo' and step and step%750==0:wx=-wx;env.set_command(vx,wx);last_switch=t
     elif course in ('straight','combo','turn') and not spec.get('forces') and step and step%1750==0:vx=-vx;wx=-wx;env.set_command(vx,wx);last_switch=t
     _,_,end,tr,info=env.step(None);debug=env.deployment_debug();gyro=env.data.sensor('body_gyro').data.copy();contacts=env.wheel_contacts();target=0. if course=='wall' else vx
     quiet=(any(contacts) and not info['body_contact'] and abs(info['pitch'])<.0872665 and abs(info['roll'])<.0872665 and np.linalg.norm(gyro[:2])<.2 and abs(info['forward_velocity']-target)<.05 and abs(info['yaw_rate']-wx)<.15)
     quiet_s=quiet_s+.002 if quiet else 0.
     if event is None:
      goal=course in ('uphill','downhill','stairs_down') and terrain_goal_reached(env,course)
      if course=='incline':goal=env.data.qpos[0]>2.8 and abs(env.data.qpos[2]-(1.35*np.tan(np.deg2rad(spec['degree']))+.03))<.03
      if course=='bumps':goal=env.data.qpos[0]>5.2 and abs(env.data.qpos[1]+15.)<.8
      if course=='wall':goal=any(env._obstacle_id in (c.geom1,c.geom2) for c in env.data.contact)
      if goal:event=t
     rows.append([info['elapsed_seconds'],*env.data.qpos[:3],info['pitch'],info['roll'],info['tilt'],info['forward_velocity'],info['yaw_rate'],*gyro,info['body_contact'],*contacts,vx,wx,last_switch,*debug])
     if end or tr:failure=info.get('termination_reason');break
     if event is not None and t>=event+4.:break
    a=np.asarray(rows);late=a[-1000:];target=0. if course=='wall' else vx
    pspan=float(np.rad2deg(np.ptp(late[:,4])));vmae=float(abs(late[:,7]-target).mean());grms=float(np.sqrt(np.square(late[:,9:11]).sum(1).mean()));contact_s=float(late[:,12].sum()*.002)
    steady=a[(a[:,0]-a[:,17])>1.5];tracking_v=float(abs(steady[:,7]-steady[:,15]).mean()) if len(steady) else 1.;tracking_w=float(abs(steady[:,8]-steady[:,16]).mean()) if len(steady) else 1.
    stable=quiet_s>=1. and pspan<2. and vmae<.05 and grms<.2 and contact_s<.05;continuous=[]
    for j,(start,d,force) in enumerate(spec.get('forces',[])):
     release=start+d;next_start=spec['forces'][j+1][0] if j+1<len(spec['forces']) else duration
     if v==0 and w==0 and course!='switching':continuous.append(rolling_quality(a,0.,release+3.,next_start))
    passed=failure is None
    if course in ('hold','push'):passed=passed and stable and pspan<1. and vmae<.025 and all(q['success'] for q in continuous)
    elif course in ('straight','combo','turn','switching'):passed=passed and tracking_v<.08 and tracking_w<.15
    else:passed=passed and event is not None and stable
    e=dict(case=name,course=course,profile=profile,seed=seed,success=bool(passed),failure=failure,elapsed_s=float(a[-1,0]),event_s=event,max_tilt_deg=float(np.rad2deg(a[:,6].max())),max_wheel_rad_s=float(abs(a[:,31:33]).max()),quiet_tail_s=quiet_s,late_pitch_range_deg=pspan,late_speed_mae=vmae,late_gyro_rms=grms,late_body_contact_s=contact_s,tracking_speed_mae=tracking_v,tracking_yaw_mae=tracking_w,continuous_recovery=continuous,inference_stopped=bool(failure and str(failure).startswith('firmware_fault')))
    e['post_arrival_observed_s']=None if event is None else max(0.,float(a[-1,0]-event-.002))
    episodes.append(e)
    if verbose:print(json.dumps(e),flush=True)
    if save_traces or not passed:np.savez_compressed(output/f'{name}_{profile}_{seed}.npz',trace=a)
    env.close();report=dict(protocol='continuous_recovery_full_C_v2',arrival_deadline_s=duration,post_arrival_observation_s=4.,late_arrival_extends_observation_only=True,policy=str(policy),firmware=str(firmware),hardware_tested=False,contact_truth_used_only_for_rewards_and_evaluation=True,termination='only sustained loss of both wheel contacts; electrical/input faults remain distinct',profiles_are_hypotheses=True,firmware_sha256=hashes,artifact_sha256={n:hashlib.sha256((policy/n).read_bytes()).hexdigest() for n in ['policy.zip','vecnormalize.pkl','run_config.json']},episodes=episodes,summary=dict(passed=sum(x['success'] for x in episodes),episodes=len(episodes)),by_course={c:dict(passed=sum(x['success'] for x in episodes if x['course']==c),episodes=sum(x['course']==c for x in episodes)) for c in sorted({x['course'] for x in episodes})})
    if tuning is not None:report['private_policy_tuning_parameters']=list(tuning)
    report['bmi088_adc'] = bmi088_adc
    if profile_settings is not None:report['profile_settings']=settings
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',type=Path,required=True);p.add_argument('--firmware',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--profiles',nargs='+',default=['nominal','lag_gain'],choices=PROFILES);p.add_argument('--seeds',type=int,nargs='+',default=[57200]);p.add_argument('--cases',nargs='+',choices=CASES);p.add_argument('--quick',action='store_true');p.add_argument('--traces',action='store_true')
 p.add_argument('--bmi088-adc', action='store_true', help='Apply the original project IMU range and 16-bit resolution')
 a=p.parse_args();evaluate(a.policy,a.firmware,a.output,a.profiles,a.seeds,a.cases or (QUICK if a.quick else STANDARD_CASES),a.traces,bmi088_adc=a.bmi088_adc)
