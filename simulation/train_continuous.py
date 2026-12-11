"""Long PPO continuation with wheel-support-only resets and frozen normalization.

No new inference network: refine v51/v55 linear feedback and the existing terrain
experts; healthy neutral/moving anchors and bounded parameter updates prevent a
high training score from silently replacing basic balance. Hardware is untouched.
"""
import argparse
from copy import deepcopy
import hashlib,json,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize
from balance_bot.continuous_recovery import ContinuousTerrainCurriculum
from balance_bot.policies import ContinuousMotionPolicy,AdaptiveContactPolicy,AdaptiveContextPolicy,RecoveryExplorationContextPolicy,ContactLocalParkingPolicy,ContactAuthorityPolicy,ContactBalancedPolicy,ContactProbingBalancedPolicy,CommonProbeBalancedPolicy,CommonRecoveryProbePolicy,AdaptiveCommonRecoveryProbePolicy
from train_recovery import collect_anchors

POLICY_FIXTURE_FILES=['context_classifier.json','selftest_context_inputs.npz','selftest_context_fixture.json','selftest_speed_inputs.npz','selftest_speed_fixture.json']

def atomic_json(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def worker(**kw):
 torch.set_num_threads(1);return ContinuousTerrainCurriculum(**kw)

def recovery_update_mask(observations,mean,std):
 indices=[449,452,455,459]
 request,contact_age,landing,air=(observations[:,indices]*std[indices]+mean[indices]).unbind(dim=1)
 new_contact=(request.abs()>.05)&(contact_age>.5)&(contact_age<=1.4)
 return new_contact|(landing>.5)|(air>.1)

class ContinuousPPO(PPO):
 def _excluded_save_params(self):return super()._excluded_save_params()+['anchor_actor','anchor_observations','anchor_mean','anchor_std']
 def configure_stage(self):
  self.stage=min(2,self.num_timesteps//8388608)
  net=self.policy.action_net
  for p in net.parameters():p.requires_grad=False
  if getattr(self,'contact_local_training',False):
   net.contact_bias.requires_grad=True
   modules=[net.residual[4]]
   if not getattr(self,'contact_only_training',False):modules+=[net.recovery_residual,net.flight]
   for module in modules:
    for p in module.parameters():p.requires_grad=True
   return
  for p in net.ground.parameters():p.requires_grad=True
  if self.stage>=1 or getattr(self,'agile_flight',False):
   for module in [net.residual,net.recovery_residual]:
    for p in module.parameters():p.requires_grad=True
  if self.stage>=(0 if getattr(self,'agile_flight',False) else 2):
   for p in net.flight.parameters():p.requires_grad=True
 def project(self):
  with torch.no_grad():
   net=self.policy.action_net;base=self.anchor_actor
   references=dict(base.named_parameters())
   for name,p in net.named_parameters():
    if not p.requires_grad:continue
    if name=='contact_bias':
     p.mul_(torch.clamp(torch.as_tensor(8.)/(p.norm()+1e-12),max=1.));continue
    assert name in references,name
    ref=references[name]
    if getattr(self,'contact_local_training',False) and name.startswith('residual.4.'):
     p[0].copy_(ref[0])
     for row in p[1:]:row.mul_(torch.clamp(torch.as_tensor((10. if name.endswith('weight') else 3.) if getattr(self,'contact_authority_training',False) else (2. if name.endswith('weight') else 1.))/(row.norm()+1e-12),max=1.))
     continue
    if ref.shape!=p.shape:
     expanded=torch.zeros_like(p);expanded[0]=ref[0];ref=expanded
    fraction=([.15,.35,.55][self.stage] if name.startswith('ground') else (.12 if name.startswith('flight') else .15))
    bound=fraction*ref.norm()+(.01 if name.endswith('bias') else .02)
    if getattr(self,'contact_local_training',False) and name.startswith('recovery_residual'):
     bound=.35*ref.norm()+.05
    if name.startswith('flight') and getattr(self,'agile_flight',False):
     # A relative bound around the tiny original flight weights cannot explore
     # deliberate nose-down/tail-clearance maneuvers. Torque stays capped8A.
     bound=torch.as_tensor(.75 if self.stage<=1 else 1.5,dtype=p.dtype)
    delta=p-ref;length=delta.norm();p.copy_(ref+delta*torch.clamp(bound/(length+1e-12),max=1.))
   # Keep the sparse230-input landing kernel and its target timing contract.
   net.recovery_residual[0].weight[:,:230].zero_()
 def mirrored(self,x):
  raw=(x*self.anchor_std+self.anchor_mean).reshape(-1,20,23).clone()
  raw[:,:,[6,7]]=raw[:,:,[7,6]];raw[:,:,[8,9]]=raw[:,:,[9,8]]
  raw[:,:,[1,3,5,11,13,17,20]]*=-1
  return ((raw.reshape(-1,460)-self.anchor_mean)/self.anchor_std).clamp(-10,10)
 def train(self):
  self.configure_stage();self.policy.set_training_mode(True);self._update_learning_rate(self.policy.optimizer);clip=self.clip_range(self._current_progress_remaining);losses=[]
  prioritize=getattr(self,'prioritize_recovery_updates',False)
  recovery_samples=total_samples=0
  scale=getattr(self,'dynamic_lr_scale',1.)
  for index,group in enumerate(self.policy.optimizer.param_groups):
   group['lr']=1e-4 if index else group['lr']*scale
  for epoch in range(self.n_epochs):
   stop=False
   for batch in self.rollout_buffer.get(self.batch_size):
    values,log_prob,entropy=self.policy.evaluate_actions(batch.observations,batch.actions)
    advantage=batch.advantages;advantage=(advantage-advantage.mean())/(advantage.std()+1e-8)
    ratio=torch.exp(log_prob-batch.old_log_prob)
    with torch.no_grad():
     kl_samples=(ratio-1)-(log_prob-batch.old_log_prob)
     kl=kl_samples.mean().item()
     if prioritize:
      recovery=recovery_update_mask(batch.observations,self.anchor_mean,self.anchor_std)
      weights=1.+2.*recovery.to(ratio.dtype)
      weights/=weights.mean()
      kl=max(kl,(kl_samples*weights).mean().item())
    if kl>1.5*self.target_kl:
     self.dynamic_lr_scale=max(.05,scale*.5);stop=True;break
    clipped_objective=torch.minimum(advantage*ratio,advantage*ratio.clamp(1-clip,1+clip))
    if prioritize:
     clipped_objective=clipped_objective*weights
     recovery_samples+=int(recovery.sum())
     total_samples+=len(recovery)
    pg=-clipped_objective.mean()
    vf=F.mse_loss(values.flatten(),batch.returns)
    idx=torch.randint(len(self.anchor_observations),(256,));obs=self.anchor_observations[idx]
    with torch.no_grad():reference=self.anchor_actor(obs)
    predicted=self.policy.action_net(obs);anchor=F.mse_loss(predicted,reference)
    mirror=F.mse_loss(self.policy.action_net(self.mirrored(obs)),predicted[:,[1,0]])
    loss=pg+self.vf_coef*vf+60.*anchor+2.*mirror
    self.policy.optimizer.zero_grad();loss.backward()
    if getattr(self,'contact_local_training',False):
     for p in self.policy.action_net.residual[4].parameters():
      if p.grad is not None:p.grad[0].zero_()
    if len(self.policy.optimizer.param_groups)>1:
     torch.nn.utils.clip_grad_norm_(self.policy.optimizer.param_groups[0]['params'],.25)
     torch.nn.utils.clip_grad_norm_(self.policy.optimizer.param_groups[1]['params'],self.max_grad_norm)
    else:torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
    self.policy.optimizer.step();self.project()
    losses.append((pg.item(),vf.item(),anchor.item(),mirror.item(),kl))
   self._n_updates+=1
   if stop:break
  if losses:
   for n,v in zip(['policy','value','anchor','mirror','kl'],np.mean(losses,axis=0)):self.logger.record('train/'+n,float(v))
   if not stop and np.mean(losses,axis=0)[-1]<.003:self.dynamic_lr_scale=min(1.,scale*1.02)
  self.logger.record('train/stage',self.stage)
  report=dict(steps=self.num_timesteps,stage=self.stage,lr_scale=getattr(self,'dynamic_lr_scale',1.),loss=np.mean(losses,axis=0).tolist() if losses else [])
  if prioritize:
   report.update(accepted_recovery_samples=recovery_samples,accepted_samples=total_samples)
  print('CONTINUOUS_UPDATE '+json.dumps(report),flush=True)

class Save(BaseCallback):
 def __init__(self,output,meta,interval):super().__init__();self.output=output;self.meta=meta;self.interval=interval;self.last=0;self.started=time.monotonic()
 def _on_step(self):
  if self.num_timesteps-self.last<self.interval:return True
  self.last=self.num_timesteps;self.training_env.env_method('set_training_steps',self.num_timesteps)
  self.save_checkpoint();return True
 def save_checkpoint(self):
  if self.meta['v57_training'].get('installed_adaptation_in_rollout'):
   for name,value in self.model.anchor_actor.named_buffers():
    if name.startswith(('innovation_','ctx_','rate_damp_')):assert torch.equal(value,getattr(self.model.policy.action_net,name)),name
  folder=self.output/f'step_{self.num_timesteps}';folder.mkdir(exist_ok=False)
  self.model.save(folder/'policy.zip');shutil.copy2(self.output/'vecnormalize.pkl',folder/'vecnormalize.pkl')
  for name in POLICY_FIXTURE_FILES:
   if (self.output/name).exists():shutil.copy2(self.output/name,folder/name)
  meta=deepcopy(self.meta);meta['v57_training']['actual_ppo_steps']=self.num_timesteps
  atomic_json(folder/'run_config.json',meta)
  hashes={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in ['policy.zip','vecnormalize.pkl','run_config.json']}
  atomic_json(folder/'READY.json',dict(steps=self.num_timesteps,hashes=hashes))
  atomic_json(self.output/'progress.json',dict(status='running',steps=self.num_timesteps,checkpoint=str(folder),elapsed_s=time.monotonic()-self.started))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=Path('runs/proprio_v55_stability/final'));p.add_argument('--warm-start',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=67108864);p.add_argument('--envs',type=int,default=8);p.add_argument('--seed',type=int,default=57101);p.add_argument('--checkpoint-interval',type=int,default=1048576);p.add_argument('--learning-rate',type=float,default=1e-5);p.add_argument('--contact-local',action='store_true');p.add_argument('--contact-authority',action='store_true');p.add_argument('--contact-balanced',action='store_true');p.add_argument('--contact-probing',action='store_true');p.add_argument('--contact-common',action='store_true')
 p.add_argument('--adapt-flight-landing',action='store_true');p.add_argument('--gae-lambda',type=float,default=.997);p.add_argument('--rollout-steps',type=int,default=4096);p.add_argument('--terrain-turns',action='store_true')
 p.add_argument('--contact-age',action='store_true')
 p.add_argument('--route-progress-reward',action='store_true')
 p.add_argument('--installed-adaptation',action='store_true')
 p.add_argument('--impact-context', action='store_true')
 p.add_argument('--bmi088-adc', action='store_true')
 p.add_argument('--firmware-wheel-measurement', action='store_true')
 p.add_argument('--ridge-curriculum', action='store_true')
 p.add_argument('--bounded-recovery-cost', action='store_true')
 p.add_argument('--terrain-intent-reward', action='store_true')
 p.add_argument('--ridge-edge-curriculum', action='store_true')
 p.add_argument('--actuator-stress-curriculum', action='store_true')
 p.add_argument('--prioritize-recovery-updates', action='store_true')
 p.add_argument('--single-ridge-practice', action='store_true')
 a=p.parse_args();assert 0<a.gae_lambda<=1 and a.rollout_steps>=512
 if a.ridge_edge_curriculum and not a.ridge_curriculum:
  p.error('--ridge-edge-curriculum requires --ridge-curriculum')
 if a.single_ridge_practice and not a.ridge_curriculum:
  p.error('--single-ridge-practice requires --ridge-curriculum')
 if a.ridge_curriculum or a.terrain_intent_reward:a.route_progress_reward=True
 if a.impact_context:a.contact_age=True
 if a.prioritize_recovery_updates and not a.contact_age:
  p.error('--prioritize-recovery-updates requires the contact-age observation')
 if a.contact_age or a.installed_adaptation:a.adapt_flight_landing=True
 if a.adapt_flight_landing:a.contact_common=True
 if a.contact_common:a.contact_probing=True
 if a.contact_probing:a.contact_balanced=True
 if a.contact_balanced:a.contact_authority=True
 if a.contact_authority:
  assert a.seed%4==0,'Contact authority requires causal contact-memory/uncertainty variant'
  a.contact_local=True
 a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);meta=json.loads((a.source/'run_config.json').read_text())
 for key, enabled in [('v58_contact_age', a.contact_age), ('v58_impact_context', a.impact_context),
                      ('v58_route_reward', a.route_progress_reward), ('v58_imu_adc', a.bmi088_adc),
                      ('v58_wheel_measurement', a.firmware_wheel_measurement),
                      ('v58_ridge_curriculum', a.ridge_curriculum), ('v58_recovery_cost', a.bounded_recovery_cost),
                      ('v58_terrain_intent_reward', a.terrain_intent_reward),
                      ('v58_ridge_edge_curriculum', a.ridge_edge_curriculum),
                      ('v58_actuator_stress_curriculum', a.actuator_stress_curriculum),
                      ('v58_single_ridge_practice', a.single_ridge_practice)]:
  if not enabled:
   meta.pop(key, None)
 for name in POLICY_FIXTURE_FILES:
  if (a.source/name).exists():shutil.copy2(a.source/name,a.output/name)
 if not a.contact_local:meta['controller']['landing_min_air_s']=.02
 env_kwargs={'config':meta['environment'],'controller':meta['controller'],'bmi088_adc':a.bmi088_adc,
             'bounded_recovery_cost':a.bounded_recovery_cost, 'terrain_intent_reward':a.terrain_intent_reward}
 if a.seed%2==0:env_kwargs['mobility']={'supervisor':{'enabled':True,'mode':'v57_learned','backoff':False},'bounded_wheel_speed':False}
 if a.firmware_wheel_measurement:
  env_kwargs.setdefault('mobility', {'supervisor':{'enabled':True,'mode':'v55','backoff':True},'bounded_wheel_speed':False})
  env_kwargs['mobility']['firmware_wheel_measurement'] = True
 if a.contact_age:env_kwargs['mobility']['supervisor']['contact_age_feature']=True
 if a.impact_context:
  env_kwargs['mobility']['supervisor'].update(impact_context=True, backoff=True,
                                            impact_pitch_corroboration=a.bmi088_adc)
 if a.route_progress_reward:env_kwargs['route_progress_reward']=True
 if a.ridge_curriculum:
  env_kwargs.update(ridge_curriculum=True, route_progress_reward=True)
 if a.ridge_edge_curriculum:
  from balance_bot.ridge_geometry import make_ridge_model
  model_path=make_ridge_model(a.output)
  env_kwargs.update(ridge_edge_curriculum=True, model_path=model_path)
 if a.actuator_stress_curriculum:
  env_kwargs['actuator_stress_curriculum']=True
 if a.single_ridge_practice:
  env_kwargs['single_ridge_practice']=True
 if a.seed%4==0:env_kwargs.update(encoder_noise_curriculum=True,control_rate_cost=1e-4)
 if a.contact_authority:env_kwargs['contact_focus']=True
 if a.contact_balanced and (a.seed==57136 or a.terrain_turns):env_kwargs['terrain_turn_curriculum']=True
 monitor_keys = ('course','rough_lesson','ridge_credits','route_stable_arrival') if a.ridge_curriculum else ()
 if a.terrain_intent_reward:monitor_keys += ('terrain_veto_s',)
 if a.ridge_edge_curriculum:monitor_keys += ('ridge_edge_mm',)
 if a.actuator_stress_curriculum:
  monitor_keys += ('actuator_stress','accel_extra_delay_steps','encoder_extra_delay_steps')
 if a.single_ridge_practice:
  monitor_keys += ('single_ridge_height_mm',)
 monitor_kwargs = {'info_keywords': monitor_keys} if monitor_keys else None
 vec=make_vec_env(worker,n_envs=a.envs,seed=a.seed,vec_env_cls=SubprocVecEnv,vec_env_kwargs={'start_method':'spawn'},env_kwargs=env_kwargs,monitor_dir=str(a.output/'monitor'),monitor_kwargs=monitor_kwargs)
 norm=VecNormalize.load(a.source/'vecnormalize.pkl',vec);norm.training=False;norm.norm_reward=False;shutil.copy2(a.source/'vecnormalize.pkl',a.output/'vecnormalize.pkl')
 if a.contact_age:
  assert (3.-norm.obs_rms.mean[452])/np.sqrt(norm.obs_rms.var[452]+norm.epsilon)<norm.clip_obs-.1,'Contact duration would saturate the fixed normalizer'
 try:
  old,anchors=collect_anchors(a.source,norm,meta);std=torch.tensor(np.sqrt(norm.obs_rms.var+norm.epsilon),dtype=torch.float32);mean=torch.tensor(norm.obs_rms.mean,dtype=torch.float32)
  raw=anchors*std+mean;mask=(raw[:,439]>.9)&(raw[:,441].abs()<.8)&(raw[:,459]<.5);anchors=anchors[mask];assert len(anchors)>500
  np.savez_compressed(a.output/'healthy_anchors.npz',observations=anchors.numpy())
  policy_class=CommonRecoveryProbePolicy if a.adapt_flight_landing else (CommonProbeBalancedPolicy if a.contact_common else (ContactProbingBalancedPolicy if a.contact_probing else (ContactBalancedPolicy if a.contact_balanced else (ContactAuthorityPolicy if a.contact_authority else (ContactLocalParkingPolicy if a.contact_local else (RecoveryExplorationContextPolicy if a.seed==57108 else (AdaptiveContextPolicy if a.seed%4==0 else (AdaptiveContactPolicy if a.seed%2==0 else ContinuousMotionPolicy))))))))
  if a.installed_adaptation:
   policy_class=AdaptiveCommonRecoveryProbePolicy
   assert hasattr(old.policy.action_net,'ctx_weight') and hasattr(old.policy.action_net,'rate_damp_params')
  actor_lr=a.learning_rate*(2. if a.contact_local else (.2 if a.seed%2==0 else 1.))
  model=ContinuousPPO(policy_class,norm,device='cpu',n_steps=a.rollout_steps,batch_size=512,n_epochs=3,gamma=.9997,gae_lambda=a.gae_lambda,learning_rate=actor_lr,clip_range=.05,target_kl=.01,use_sde=True,sde_sample_freq=100,policy_kwargs=old.policy_kwargs,seed=a.seed,verbose=1)
  model.prioritize_recovery_updates=a.prioritize_recovery_updates
  current=model.policy.state_dict()
  if a.installed_adaptation:
   for key,value in old.policy.state_dict().items():
    if key.startswith(tuple('action_net.'+prefix for prefix in ['innovation_','ctx_','rate_damp_'])):current[key]=value
  initializer=old if a.warm_start is None else PPO.load(a.warm_start/'policy.zip',device='cpu')
  for key,value in initializer.policy.state_dict().items():
   if key.startswith('action_net.'):
    if a.installed_adaptation and key.startswith(tuple('action_net.'+prefix for prefix in ['innovation_','ctx_','rate_damp_'])):
     assert torch.equal(value,current[key]),'Warm start would replace installed adaptation: '+key
     continue
    assert key in current,key
    if current[key].shape==value.shape:current[key]=value
    elif key.endswith(('residual.4.weight','residual.4.bias')):
     current[key][0]=value[0]
    else:raise ValueError(key)
  model.policy.load_state_dict(current);model.policy.log_std.data.fill_(-6.3 if a.seed%2==0 else -7.);model.policy.log_std.requires_grad=False
  if a.seed==57108 or a.contact_local:
   model.policy.exploration_up_scale.fill_(float(std[439]));model.policy.exploration_up_offset.fill_(float(mean[439]))
  if a.contact_local:
   model.policy.action_net.landing_taper_low.copy_(old.policy.action_net.command_taper_low)
   model.policy.action_net.landing_taper_high.copy_(old.policy.action_net.command_taper_high)
  if a.contact_balanced:
   indices=list(model.policy.action_net.balance_indices)
   model.policy.action_net.balance_zero.copy_((-mean[indices]/std[indices]).clamp(-10,10))
  if a.seed%4==0:
   n0=np.clip(-float(mean[452])/float(std[452]),-10,10);n1=np.clip((1.-float(mean[452]))/float(std[452]),-10,10)
   model.policy.action_net.contact_threshold.fill_(.5*(n0+n1))
  elif a.seed%2==0:
   model.policy.action_net.command_taper_low.fill_(.08);model.policy.action_net.command_taper_high.fill_(.4)
  model.anchor_actor=deepcopy(old.policy.action_net).eval()
  for param in model.anchor_actor.parameters():param.requires_grad=False
  model.anchor_observations=anchors;model.anchor_mean=mean;model.anchor_std=std;model.stage=0;model.agile_flight=(a.seed%2==0);model.contact_local_training=a.contact_local;model.contact_authority_training=a.contact_authority;model.contact_only_training=((a.contact_local and a.seed==57112) or a.contact_authority) and not a.adapt_flight_landing;model.configure_stage()
  meta['qualification_complete']=False;meta['hardware_approved']=False;meta['v57_training']=dict(method='PPO continuous multi-terrain recovery, existing v51/v55 expert architecture',source=str(a.source),source_hashes={n:hashlib.sha256((a.source/n).read_bytes()).hexdigest() for n in ['policy.zip','vecnormalize.pkl','run_config.json']},requested_ppo_steps=a.steps,actual_ppo_steps=0,seed=a.seed,continuous_recovery=True,termination='both wheels have no terrain contact continuously1.2s; never pitch/roll/contact',training_horizon_s=30,observations=460,no_new_actor_network=True,integer_RPM_and_C620_current=True,nominal_torque_limit_nm=.12,current_limit_a=8.,anchor_samples=len(anchors),healthy_neutral_anchors_included=True,state_dependent_noise_refresh_steps=100,landing_sparse_inputs=230,hardware_tested=False)
  meta['v57_training']['warm_start']=None if a.warm_start is None else dict(path=str(a.warm_start),sha256=hashlib.sha256((a.warm_start/'policy.zip').read_bytes()).hexdigest(),reason='Valid balance/motion warmup; corrected bump-lane geometry in this run')
  if a.installed_adaptation:
   meta['v57_training'].update(installed_adaptation_in_rollout=True,
       installed_component_buffer_names=[name for name,_ in model.anchor_actor.named_buffers() if name.startswith(('innovation_','ctx_','rate_damp_'))],
       installed_components_frozen=True,rollout_actor_matches_export_actor=True,
       anchor_actor_includes_installed_neutral_and_forward_rate_adaptation=True)
  meta['v57_training']['variant']='agile_air_and_landing_recovery' if model.agile_flight else 'conservative_air_feedback'
  meta['v57_training']['collision_mode']='v57_learned' if model.agile_flight else 'v55'
  meta['v57_training']['moving_hold_feature']='causal contact memory in latest hold channel, neutral parking unchanged' if model.agile_flight else 'original parking flag'
  meta['v57_training']['added_hidden_layers']=0
  meta['v57_training']['added_residual_output_neurons']=2 if model.agile_flight else 0
  meta['v57_training']['actor_learning_rate']=actor_lr
  meta['v57_training']['separate_critic_learning_rate']=1e-4 if model.agile_flight else None
  meta['v57_training']['adaptive_KL_learning_rate']=True
  meta['v57_training']['encoder_jitter_augmentation']=a.seed%4==0
  meta['v57_training']['control_rate_cost']=1e-4 if a.seed%4==0 else 0.
  meta['v57_training']['healthy_ground_taper_preserved']=a.seed%4==0
  meta['v57_training']['training_only_recovery_sde_scale']=8. if a.seed==57108 or a.contact_local else 1.
  meta['v57_training']['recovery_exploration_trigger']='causal contact memory, moving request and upZ<cos20deg; deterministic actor unchanged' if a.seed==57108 or a.contact_local else None
  meta['v57_training']['contact_local_training']=a.contact_local
  meta['v57_training']['healthy_foundation_frozen']=a.contact_local
  meta['v57_training']['contact_conditioned_bias_scalars']=64 if a.contact_local else 0
  meta['v57_training']['source_landing_taper_and_detector_preserved']=a.contact_local
  meta['v57_training']['contact_only_training']=model.contact_only_training
  meta['v57_training']['source_flight_and_landing_weights_frozen']=model.contact_only_training
  if a.contact_authority:
   meta['v57_training'].update(contact_authority_training=True,added_residual_output_neurons=3,contact_common_logit_scale=6.,contact_differential_logit_scale=2.,contact_focus=True,source_phase_heading_preserved=True)
  if a.contact_balanced:
   meta['v57_training'].update(balance_first_contact=True,balance_zero_scalars=61,
       contact_baseline='fixed source virtual-neutral balance; original request feeds contact readouts/rewards',
       virtual_observation_used_only_for_fixed_contact_ground_branch=True,original_flight_observation_preserved=True)
   meta['v57_training']['terrain_turn_curriculum']=a.seed==57136 or a.terrain_turns
   meta['v57_training']['terrain_turn_variant']='Alternating gentle yaw onbumps and brief paired yaw pulses duringramp/step traversal.' if a.seed==57136 or a.terrain_turns else 'Original straight-terrain curriculum; independent reference seed.'
  if a.contact_probing:
   meta['v57_training'].update(contact_probing_exploration=True,
       recovery_exploration_trigger='causal moving contact, including upright stalls; disabled flight/landing/neutral; sampling and likelihood both8xSDEfeatures',
       deterministic_actor_unchanged_by_exploration=True)
  if a.contact_common:
   meta['v57_training'].update(common_correlated_sde=True,exploration_action_correlation=.95,
       likelihood='joint2DGaussian with matching correlated SDE weight sampling; SB3 variance floor retained',
       deterministic_actor_unchanged_by_noise_correlation=True)
  meta['v57_training'].update(gae_lambda=a.gae_lambda,rollout_steps_per_env=a.rollout_steps,
      environments=a.envs,gae_geometric_time_constant_s=-.002/np.log(.9997*a.gae_lambda),
      adapt_flight_and_landing=a.adapt_flight_landing)
  if a.adapt_flight_landing:
   meta['v57_training'].update(recovery_exploration_trigger='moving causalcontact OR inferredflight>0.1 OR landingrecovery;8xjointSDE; neutral/healthy remain1x',
       variant='fixed healthy ground/heading/neutral;trainexistingflight/landingexpertsandcontactreadouts',
       source_flight_and_landing_weights_frozen=False)
  if a.contact_age:
   meta['v58_contact_age']=dict(enabled=True,latest_feature_index=452,raw_value='1+min(1000,causalholdticks)*.002',
       maximum_duration_s=2.,neutral_parking_feature_unchanged=True,additional_observations=0,additional_actor_parameters=0,
       sensor_or_controller_memory_only=True,truth_contact_or_terrain_input=False,inference_stop_rule_added=False)
  if a.impact_context:
   meta['v58_impact_context'] = dict(enabled=True, trailing_samples=3, sample_s=.002,
       minimum_forward_and_upward_impulse_m_s=.04, maximum_forward_to_upward_ratio=4.1 if a.bmi088_adc else 2.25,
       pitch_corroboration=a.bmi088_adc, minimum_pitch_rate_change_rad_s=1. if a.bmi088_adc else None,
       fallback='source wall backoff and balance', upward_response='learned hold with original forward intent',
       actor_shape_unchanged=True, terrain_truth_used=False, inference_stop_rule_added=False)
  if a.bmi088_adc:
   from balance_bot.proprio import BMI088_ACCEL_LSB, BMI088_GYRO_LSB
   meta['v58_imu_adc'] = dict(enabled=True, accel_lsb_m_s2=BMI088_ACCEL_LSB, gyro_lsb_rad_s=BMI088_GYRO_LSB,
                            signed_bits=16, source='RL_car/Drivers/Chip/bmi088/BMI088driver.h')
  if a.firmware_wheel_measurement:
   meta['v58_wheel_measurement'] = dict(enabled=True, source='User/RL/rl_wheel_measurement.h',
       spike_threshold_rad_s=60., abrupt_change_rad_s=20., admit_after_samples=3,
       applies_before_observer_and_policy=True, torque_or_inference_override=False)
  if a.ridge_curriculum:
   meta['v58_ridge_curriculum'] = dict(enabled=True, high_lesson_fraction_of_rough_episodes=.35,
       high_ridge_height_m=[.015,.019], low_ridge_height_m=[.006,.010],
       short_fraction_of_high_lessons=.65, short_ridges=3, full_ridges=12,
       safe_clearance_reward_per_ridge=2., safe_duration_s=.1,
       training_reward_only=True, full_evaluation_geometry_unchanged=True)
  if a.bounded_recovery_cost:
   meta['v58_recovery_cost'] = dict(enabled=True, smooth_compression_below_rate=-16.,
       lower_rate_bound=-20., gamma=.9997, step_s=.002, discounted_cost_bound=-20.*.002/(1.-.9997),
       unsupported_penalty=150., training_reward_only=True)
  if a.terrain_intent_reward:
   meta['v58_terrain_intent_reward'] = dict(enabled=True, training_reward_only=True,
       courses=['uphill','downhill','stairs_down','bumps'], trigger='reactive hold and abs(outer_forward)>.15',
       target='rate-limited operator request before collision supervisor', genuine_wall_reward_unchanged=True,
       actor_observation_unchanged=True, termination_unchanged=True)
  if a.ridge_edge_curriculum:
   meta['v58_ridge_edge_curriculum'] = dict(enabled=True, bevels_mm=[12,24], heights_mm=[8,18],
       bevel_fraction_of_high_rough_by_stage=[.50,.35,.20],
       bevel24_fraction_of_beveled_by_stage=[.8,.6,.4],
       model_path=str(model_path), model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
       actor_observation_unchanged=True, standard_square_course_unchanged=True)
  if a.actuator_stress_curriculum:
   from balance_bot.continuous_recovery import ACTUATOR_STRESS_FRACTION, ACTUATOR_STRESS_GAINS
   meta['v58_actuator_stress_curriculum'] = dict(enabled=True, fraction=ACTUATOR_STRESS_FRACTION,
       gain_ranges=ACTUATOR_STRESS_GAINS, gain_weights=[.25,.35,.40], lag_fraction=.75,
       lag_action_delay_steps=[2,4], lag_motor_tau_s=[.008,.016],
       fast_action_delay_steps=[0,1], fast_motor_tau_s=[0.,.006],
       common_sensor_delay_steps=[0,2], accel_and_encoder_extra_steps=[0,1],
       parameters_are_simulation_hypotheses=True, actor_input_shape_unchanged=True,
       runtime_freshness_and_current_limits_unchanged=True)
  if a.prioritize_recovery_updates:
   meta['v57_training']['prioritized_recovery_updates'] = dict(
       enabled=True, policy_loss_weight=3., max_contact_age_s=.4,
       phase_source='current normalized actor observation; air, landing or early learned contact',
       mean_normalized_weights=True, kl_guard='max of ordinary and phase-weighted KL',
       reward_and_runtime_unchanged=True)
  if a.single_ridge_practice:
   from balance_bot.continuous_recovery import SINGLE_RIDGE_FRACTION, SINGLE_RIDGE_SECONDS
   meta['v58_single_ridge_practice'] = dict(enabled=True, fraction_of_rough_episodes=SINGLE_RIDGE_FRACTION,
       time_limit_s=SINGLE_RIDGE_SECONDS, time_limit_is_training_truncation=True,
       height_bands_mm_by_stage=[[8,13],[11,16],[14,17]], hard_height_mm=[17,19],
       hard_fraction_by_stage=[.50,.65,.80], actor_observation_unchanged=True,
       full_course_and_runtime_unchanged=True)
  if a.route_progress_reward:
   meta['v58_route_reward']=dict(enabled=True,reward_only=True,actor_observations_unchanged=True,
       courses=['uphill','downhill','stairs_down','bumps'],progress='worldvelocity projected onto initial course heading; respects downhill/stair reverse world direction',
       lane_deadband_m=.4,lane_cost=2.,heading_cost=.75,heading_reference='initial yaw plus integrated filtered yaw command',
       recovery_priority='.1+.9*exp(-(tilt/.45)^4)',stable_arrival_bonus_rate=6.,quiet_hold_s=.5,
       arrival_only_bonus=0,termination_unchanged=True,flat_obstacle_reward_unchanged=True,
       diagnostic='route_reward_diagnostic.json:5/16 failedbumps enduprightandmoving outsidecourse')
  meta['v57_training']['agile_flight_projection_absolute_budgets']=[.75,1.5] if model.agile_flight else None
  for n in ['train_continuous.py','train_recovery.py','balance_bot/continuous_recovery.py','balance_bot/deployment_state.py','balance_bot/mobility.py','balance_bot/collision_recovery.py','balance_bot/stability_lab.py','balance_bot/policies.py','balance_bot/common_exploration.py','balance_bot/policy.py','balance_bot/recovery.py','balance_bot/proprio.py','balance_bot/env.py','balance_bot/assets/balance_bot_continuous.xml','export_actor.py','export_board_selftest.py','deployment/contact_age_runtime.py','deployment/impact_context_runtime.py','deployment/v58_impact_direction.h','deployment/v57_contact_observer.h','deployment/v57_runtime_template/SOURCE_MANIFEST.json']:
   target=a.output/'implementation'/n;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(n,target)
  shutil.copy2('balance_bot/ridge_geometry.py',a.output/'implementation/balance_bot/ridge_geometry.py')
  atomic_json(a.output/'run_config.json',meta);initial=a.output/'initial';initial.mkdir();model.save(initial/'policy.zip');shutil.copy2(a.source/'vecnormalize.pkl',initial/'vecnormalize.pkl');atomic_json(initial/'run_config.json',meta)
  atomic_json(a.output/'progress.json',dict(status='running',steps=0,checkpoint=str(initial)))
  callback=Save(a.output,meta,a.checkpoint_interval);model.learn(total_timesteps=a.steps,callback=callback,log_interval=4)
  model.save(a.output/'policy.zip');meta['v57_training']['actual_ppo_steps']=model.num_timesteps;atomic_json(a.output/'run_config.json',meta);atomic_json(a.output/'COMPLETE.json',dict(actual_ppo_steps=model.num_timesteps,qualified=False))
  atomic_json(a.output/'progress.json',dict(status='complete',steps=model.num_timesteps,checkpoint=str(a.output)))
 finally:norm.close()
if __name__=='__main__':main()
