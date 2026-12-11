"""v53 PPO continuation with frozen sensor normalization and v51/v52 anchors."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, SubprocVecEnv
from balance_bot.recovery import RecoveryDriveEnv, RECOVERY_CONFIG
from balance_bot.policies import ManeuverRecoveryPolicy, ManeuverLogitRecoveryPolicy


class RecoveryCurriculum(RecoveryDriveEnv):
    def __init__(self, **kwargs):
        super().__init__(scene='terrain', route=None, randomize_dynamics=True, **kwargs)
        self.stage = 0
        self._geometry = (self.model.geom_pos.copy(), self.model.geom_size.copy())

    def set_stage(self, stage):
        self.stage = int(stage)

    def reset(self, **kwargs):
        self.model.geom_pos[:] = self._geometry[0]
        self.model.geom_size[:] = self._geometry[1]
        self._obstacle_id = None
        # Seed route sampling independently, before the parent reset samples pitch.
        if kwargs.get('seed') is not None:
            self.domain_rng = np.random.default_rng(kwargs['seed']+17053)
        rng = self.domain_rng
        self.course = str(rng.choice(['straight','compound','uphill','uphill_compound','obstacle','stairs_down'],
                                     p=[.18,.25,.12,.08,.12,.25]))
        route = {'straight':'flat','compound':'flat','obstacle':'flat','uphill_compound':'uphill'}.get(self.course,self.course)
        self.fixed_route = route
        height = [.03,.05,.10,.20][min(self.stage,3)]
        speed = float(rng.uniform(.25,1.))
        turn = float(rng.choice([-1,1])*rng.uniform(.4,1.5)) if self.course == 'compound' else 0.
        if self.course == 'uphill_compound':
            turn=float(rng.choice([-1,1])*rng.uniform(.03,.12))
        options = dict(kwargs.get('options') or {})
        options.update(route=route, command=(speed,turn))
        if self.course == 'compound':
            options['spawn_offset'] = (0.,-15.,0.)
        if self.course == 'stairs_down':
            if self.stage and rng.random()<.25:
                height=[.03,.05,.10,.20][int(rng.integers(self.stage))]
            self.configure_steps(height)
            options.update(spawn_height=2*height+.0302)
        if self.course == 'obstacle':
            self.configure_obstacle(height=float(rng.uniform(.015,min(height,.06))), offset=float(rng.uniform(-.08,.08)))
        kwargs['options'] = options
        result = super().reset(**kwargs)
        self._manual_command = True
        self._compound_sign = np.sign(turn)
        return result

    def step(self, action):
        # Reverse curvature every 1.5s so combined trajectories stay on flat ground.
        if self.course in ('compound','uphill_compound') and self._steps and self._steps % 750 == 0:
            self.set_command(self.command[0], -self.command[1])
        return super().step(action)


def worker(**kwargs):
    torch.set_num_threads(1)
    return RecoveryCurriculum(**kwargs)


class AnchoredPPO(PPO):
    def _excluded_save_params(self):
        return super()._excluded_save_params()+['anchor_actor','anchor_observations']

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        losses = []
        for epoch in range(self.n_epochs):
            stop = False
            for batch in self.rollout_buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations,batch.actions)
                advantage = batch.advantages
                advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                log_ratio = log_prob-batch.old_log_prob
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    kl = ((ratio-1)-log_ratio).mean().item()
                if kl > 1.5*self.target_kl:
                    stop = True
                    break
                pg = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip,1+clip)).mean()
                vf = F.mse_loss(values.flatten(),batch.returns)
                # Anchors are successful baseline trajectories, shared across scenes.
                indices = torch.randint(len(self.anchor_observations),(min(512,self.batch_size),))
                anchor_obs = self.anchor_observations[indices]
                with torch.no_grad():
                    reference = self.anchor_actor(anchor_obs)
                anchor_loss = F.mse_loss(self.policy.action_net(anchor_obs),reference)
                loss = pg+self.vf_coef*vf+40.*anchor_loss
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step()
                losses.append((pg.item(),vf.item(),anchor_loss.item(),kl))
            self._n_updates += 1
            if stop:
                break
        self.logger.record('train/updates',self._n_updates)
        if losses:
            for name,value in zip(('policy','value','anchor','kl'),np.mean(losses,axis=0)):
                self.logger.record('train/'+name,float(value))
        print('PPO_RECOVERY '+json.dumps(dict(steps=self.num_timesteps, updates=self._n_updates,
              loss=np.mean(losses,axis=0).tolist() if losses else [], stage=self.stage)),flush=True)


def collect_anchors(source, normalizer, meta):
    old = PPO.load(source/'policy.zip',device='cpu')
    rows = []
    for course in ('hold','straight','compound','uphill','stairs_down'):
        env = RecoveryDriveEnv(config=meta['environment'],controller=meta['controller'],scene='flat' if course in ('hold','straight','compound') else 'terrain',
                               route='flat' if course in ('hold','straight','compound') else course,
                               reward_speed_frame='body',randomize_commands=False,max_episode_steps=6001)
        obs,_ = env.reset(seed=5301,options={'command':(0. if course=='hold' else 1.,1. if course=='compound' else 0.)})
        env.distance_limit=1000
        for step in range(4500):
            if course=='compound' and step and step%750==0:
                env.set_command(1.,-env.command[1])
                obs=env._observation()
            normalized=normalizer.normalize_obs(obs[None])
            action,_=old.predict(normalized,deterministic=True)
            if step%4==0:
                rows.append(normalized[0].copy())
            obs,_,ended,truncated,_=env.step(action[0])
            if ended or truncated:
                break
        env.close()
    return old,torch.as_tensor(np.asarray(rows),dtype=torch.float32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('runs/proprio_v52_stability/final'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=262144)
    p.add_argument('--n-envs',type=int,default=8)
    p.add_argument('--stage',type=int,choices=range(4),default=0)
    p.add_argument('--maneuver',action='store_true')
    p.add_argument('--freeze-base',action='store_true',help='restore/freeze v52 experts; train only independent-wheel maneuver branch')
    p.add_argument('--logit-maneuver',action='store_true')
    p.add_argument('--sde',action='store_true',help='temporally coherent state-dependent exploration,128ms noise resampling')
    p.add_argument('--learning-rate',type=float,default=1e-5)
    a=p.parse_args()
    if a.output.exists():
        p.error('Choose a new output directory')
    a.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(5300)
    meta=json.loads((a.source/'run_config.json').read_text())
    vec=make_vec_env(worker,n_envs=a.n_envs,seed=5300,vec_env_cls=SubprocVecEnv,
                     vec_env_kwargs={'start_method':'spawn'},env_kwargs={
                     'config':meta['environment'],'controller':meta['controller'],
                     'recovery':RECOVERY_CONFIG,'reward_speed_frame':'body',
                     'max_episode_steps':6000},monitor_dir=str(a.output/'monitor'))
    norm=VecNormalize.load(a.source/'vecnormalize.pkl',vec)
    norm.training=False
    norm.norm_reward=False
    try:
        anchor_source=Path('runs/proprio_v52_stability/final')
        _,anchors=collect_anchors(anchor_source,norm,meta)
        old=PPO.load(a.source/'policy.zip',device='cpu')
        anchor_model=PPO.load(anchor_source/'policy.zip',device='cpu')
        policy_class=ManeuverLogitRecoveryPolicy if a.logit_maneuver else (ManeuverRecoveryPolicy if a.maneuver else type(old.policy))
        policy_kwargs=deepcopy(old.policy_kwargs)
        if a.sde:
            policy_kwargs['log_std_init']=-6.
        model=AnchoredPPO(policy_class,norm,device='cpu',seed=5300,n_steps=1024,batch_size=512,n_epochs=3,
                          gamma=.999,gae_lambda=.99,learning_rate=a.learning_rate,clip_range=.05,target_kl=.01,
                          use_sde=a.sde,sde_sample_freq=64,
                          verbose=1,policy_kwargs=policy_kwargs)
        transferred=old.policy.state_dict()
        if transferred['log_std'].shape!=model.policy.log_std.shape:
            transferred.pop('log_std')
        transfer=model.policy.load_state_dict(transferred,strict=False)
        assert not transfer.unexpected_keys
        assert all((k=='log_std') or ((a.maneuver or a.logit_maneuver) and k.startswith('action_net.maneuver.')) for k in transfer.missing_keys)
        if a.logit_maneuver and hasattr(old.policy.action_net,'maneuver') and not hasattr(old.policy.action_net,'maneuver_in_logits'):
            with torch.no_grad():
                factor=old.policy.action_net.maneuver_scale/model.policy.action_net.maneuver_scale
                model.policy.action_net.maneuver[4].weight.mul_(factor)
                model.policy.action_net.maneuver[4].bias.mul_(factor)
        if a.freeze_base:
            if not hasattr(model.policy.action_net,'maneuver'):
                p.error('freeze-base requires a maneuver actor')
            base_result=model.policy.action_net.load_state_dict(anchor_model.policy.action_net.state_dict(),strict=False)
            assert not base_result.unexpected_keys and all(k.startswith('maneuver.') for k in base_result.missing_keys)
            for name,parameter in model.policy.action_net.named_parameters():
                if not name.startswith('maneuver.'):
                    parameter.requires_grad=False
        model.anchor_actor=deepcopy(anchor_model.policy.action_net).eval()
        for parameter in model.anchor_actor.parameters():
            parameter.requires_grad=False
        model.anchor_observations=anchors
        model.policy.log_std.requires_grad=False
        with torch.no_grad():
            model.policy.log_std.fill_(-6. if a.sde else -4.)
        for parameter in model.policy.action_net.flight.parameters():
            parameter.requires_grad=False
        # The M7 recovery kernel deliberately skips old history columns 0..229.
        # Preserve this sparse contract while learning the recent recovery history.
        if model.policy.action_net.recovery_residual[0].weight.requires_grad:
            model.policy.action_net.recovery_residual[0].weight.register_hook(
                lambda grad:torch.cat((torch.zeros_like(grad[:,:230]),grad[:,230:]),dim=1))
        meta.update(training_source=str(a.source),reward_speed_frame='body',qualification_complete=False,
                    algorithm='PPO continuation with v52 action anchors, frozen flight and normalization',
                    recovery_training={'failure':RECOVERY_CONFIG,'seed':5300,'requested_steps':a.steps,
                        'n_envs':a.n_envs,'anchor_samples':len(anchors),'anchor_weight':40.,
                        'course_probabilities':dict(straight=.18,compound=.25,uphill=.12,uphill_compound=.08,obstacle=.12,stairs_down=.25),
                        'step_heights_m':[.03,.05,.10,.20], 'stage_promotion':'explicit --stage after held-out passage/recovery and baseline regressions',
                        'actor_privileged_inputs':False,'obstacle_anticipation_sensor_available':False,
                        'source_hashes':{n:hashlib.sha256((a.source/n).read_bytes()).hexdigest() for n in ('policy.zip','vecnormalize.pkl','run_config.json')},
                        'frozen_flight':True,'frozen_observation_statistics':True,'hardware_tested':False})
        meta['recovery_training']['maneuver_branch']=hasattr(model.policy.action_net,'maneuver')
        meta['recovery_training']['maneuver_in_logits']=hasattr(model.policy.action_net,'maneuver_in_logits')
        meta['recovery_training']['v52_experts_restored_and_frozen']=a.freeze_base
        meta['recovery_training']['maneuver_gate']='nonzero requested forward, grounded IMU gate; no terrain labels'
        meta['recovery_training']['exploration']={'sde':a.sde,'resample_steps':64 if a.sde else 1,
                                                 'log_std':-6. if a.sde else -4.,'learning_rate':a.learning_rate}
        code_files=['train_recovery.py','balance_bot/recovery.py','balance_bot/policies.py']
        meta['recovery_training']['code_sha256']={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in code_files}
        for name in code_files:
            destination=a.output/'training_sources'/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(name,destination)
        (a.output/'run_config.json').write_text(json.dumps(meta,indent=2)+'\n')
        # Mastery progression is deliberate: do not expose 200mm drops before the
        # 30mm stage passes the independent recovery criteria.
        model.stage=a.stage
        norm.env_method('set_stage',a.stage)
        model.learn(total_timesteps=a.steps,log_interval=4)
        model.save(a.output/'policy.zip')
        shutil.copy2(a.source/'vecnormalize.pkl',a.output/'vecnormalize.pkl')
        meta['recovery_training']['actual_steps']=model.num_timesteps
        source_meta=json.loads((a.source/'run_config.json').read_text())
        prior=source_meta.get('recovery_training',{})
        meta['recovery_training']['cumulative_steps']=model.num_timesteps+prior.get('cumulative_steps',prior.get('actual_steps',0))
        meta['recovery_training']['actual_stage']=model.stage
        (a.output/'run_config.json').write_text(json.dumps(meta,indent=2)+'\n')
    finally:
        norm.close()


if __name__=='__main__':
    main()
