"""IMU/轮速历史策略：随机化动力学、延迟示范和 PPO；不使用地形/定位 actor 输入。"""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs/.matplotlib"))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from balance_bot import ResponsiveDriveEnv
from balance_bot.benchmark import benchmark_policy, STRESS_SCENARIOS
from balance_bot.policies import BoundedMeanPolicy
from balance_bot.proprio import ProprioDriveEnv, TRAINING_UNCERTAINTY
from balance_bot.robustness import PROFILES
from balance_bot.warm_start import identify_reference


def worker(**kwargs):
    torch.set_num_threads(1)
    return ProprioDriveEnv(**kwargs)


def pretrain(model, normalizer, reference, seconds, updates, seed):
    rng = np.random.default_rng(seed)
    normalizer.reset()
    normalizer.env_method("reference_action", reference)
    observations, actions = [], []
    for step in range(round(seconds / 0.002)):
        raw = normalizer.get_original_obs().copy()
        target = np.asarray(normalizer.env_method("reference_action"))
        observations.append(raw)
        actions.append(target)
        normalizer.step(target)
        if step and step % 10000 == 0:
            print(f"PROPRIO_DEMONSTRATIONS seconds={step * .002:.0f}", flush=True)
    # 定向覆盖高速换向、原地反向转弯和长时间停车。
    limits = [1.0, 1.5]
    for name, forward, turn, duration in STRESS_SCENARIOS:
        for _ in range(round(duration / .002)):
            raw = np.asarray(normalizer.env_method("set_command", forward * 4, turn * limits[1]))
            target = np.asarray(normalizer.env_method("reference_action"))
            observations.append(raw)
            actions.append(target)
            normalizer.step(target)
        print("PROPRIO_SCRIPT", name, flush=True)
    raw, labels = np.concatenate(observations), np.concatenate(actions)
    minimum = np.tile([.1, .1, .1, .5, 1, 1, .8, .8, .5, .5, .6, .6, .6, .6, .1, .5], 5)
    normalizer.obs_rms.var = np.maximum(normalizer.obs_rms.var, minimum ** 2)
    normalizer.training = False
    inputs = torch.as_tensor(normalizer.normalize_obs(raw), device=model.device)
    targets = torch.as_tensor(labels, device=model.device)
    parameters = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=0.0005)
    for update in range(updates):
        indices = torch.as_tensor(rng.integers(len(inputs), size=1024), device=model.device)
        predicted = model.policy._predict(inputs[indices], deterministic=True)
        weight = torch.where(targets[indices].abs() < 0.8, 3.0, 1.0)
        loss = (torch.square(predicted - targets[indices]) * weight).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % 1000 == 0:
            print(f"PROPRIO_WARM_START update={update} loss={loss.item():.7f}", flush=True)
    return {"samples": len(raw), "updates": updates, "final_batch_loss": loss.item(),
            "minimum_std": minimum.tolist(), "offline_reference": reference}


class Checkpoint(BaseCallback):
    def __init__(self, output, factory, interval):
        super().__init__()
        self.output, self.factory, self.interval = output, factory, interval
        self.last, self.best = 0, float("inf")
        self.history = []

    def evaluate(self, label):
        reports = {}
        scenarios = [(name, speed * 4, turn * 1.5, duration) for name, speed, turn, duration in STRESS_SCENARIOS]
        for profile in ("nominal", "combined", "latency"):
            factory = partial(self.factory, uncertainty=PROFILES[profile])
            report, _ = benchmark_policy(self.model, self.training_env, factory, seeds=(1800, 1801), scenarios=scenarios)
            reports[profile] = report
        score = sum(report["score"] for report in reports.values())
        folder = self.output / "checkpoints" / label
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save(folder / "policy.zip")
        self.training_env.save(folder / "vecnormalize.pkl")
        shutil.copy2(self.output / "run_config.json", folder / "run_config.json")
        (folder / "benchmark.json").write_text(json.dumps({"profiles": reports, "score": score, "ppo_steps": self.num_timesteps}, indent=2) + "\n")
        row = {"ppo_steps": self.num_timesteps, "checkpoint": label, "score": score,
               "profiles": {key: value["summary"] for key, value in reports.items()}}
        self.history.append(row)
        (self.output / "checkpoint_history.json").write_text(json.dumps(self.history, indent=2) + "\n")
        if score < self.best:
            self.best = score
            best = self.output / "best"
            best.mkdir(exist_ok=True)
            for name in ("policy.zip", "vecnormalize.pkl", "run_config.json", "benchmark.json"):
                shutil.copy2(folder / name, best / name)
        self.last = self.num_timesteps
        print("PROPRIO_EVAL " + json.dumps(row), flush=True)

    def _on_step(self):
        if self.num_timesteps - self.last >= self.interval:
            self.evaluate(f"step_{self.num_timesteps}")
        return True

    def _on_training_end(self):
        if self.last != self.num_timesteps:
            self.evaluate(f"step_{self.num_timesteps}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=100)
    parser.add_argument("--warm-updates", type=int, default=15000)
    parser.add_argument("--checkpoint-every", type=int, default=150000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if min(args.steps, args.n_envs, args.seconds, args.warm_updates, args.checkpoint_every) <= 0:
        parser.error("Training sizes must be positive")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    probe = ResponsiveDriveEnv(randomize_commands=False)
    probe.frame_skip, probe.dt = 1, .002
    reference = identify_reference(probe, yaw_magnitudes=(.02, .04, .06, .07, .08, .085, .09, .095,
                                                        .1, .105, .11, .115, .12, .15, .2))
    probe.close()
    config = {"torque_limit": .12, "action_alpha": 1.0, "command_interval": [500, 1501]}
    controller = {"history": 5, "stride": 5, "forward_rate": 1.5, "brake_rate": 3.0,
                  "turn_rate": 6.0, "tilted_rate": 1.0}
    factory = partial(ProprioDriveEnv, config=config, controller=controller)
    env = VecNormalize(make_vec_env(worker, n_envs=args.n_envs, seed=args.seed,
                                   vec_env_cls=SubprocVecEnv, vec_env_kwargs={"start_method": "spawn"},
                                   env_kwargs={"config": config, "controller": controller, "randomize_dynamics": True},
                                   monitor_dir=str(args.output / "monitor")), norm_obs=True, norm_reward=True, gamma=.999)
    try:
        model = PPO(BoundedMeanPolicy, env, device="cpu", seed=args.seed, verbose=1,
                    n_steps=1024, batch_size=1024, n_epochs=3, gamma=.999, gae_lambda=.99,
                    target_kl=.01, clip_range=.1, learning_rate=lambda progress: 1e-6 + 9e-6 * progress,
                    policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}, "log_std_init": -4.5},
                    tensorboard_log=str(args.output / "logs"))
        metadata = {"profile": "proprio", "environment": config, "controller": controller,
                    "randomization": TRAINING_UNCERTAINTY, "observation_shape": [80], "control_hz": 500,
                    "command_limits": [1., 1.5], "frame_skip": 1, "seed": args.seed,
                    "actor_sensor_sources": ["IMU gravity/gyro", "C620 rotor rpm", "controller command/action state", "wheel odometry"],
                    "online_reference_controller": False, "scene": "flat", "motor_torque_is_calibrated": False}
        metadata["warm_start"] = pretrain(model, env, reference, args.seconds, args.warm_updates, args.seed)
        (args.output / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        callback = Checkpoint(args.output, factory, args.checkpoint_every)
        callback.init_callback(model)
        callback.evaluate("warm_start")
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=10)
        model.save(args.output / "policy.zip")
        env.save(args.output / "vecnormalize.pkl")
    finally:
        env.close()


if __name__ == "__main__":
    main()
