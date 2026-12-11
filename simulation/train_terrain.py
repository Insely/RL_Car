"""训练可配置速度范围的地形策略：离线示范热启动，再用 PPO 微调。"""

import argparse
import json
import os
from pathlib import Path
import shutil
import math
from collections import Counter, deque

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs/.matplotlib"))

import mujoco
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from balance_bot import ResponsiveDriveEnv
from balance_bot.policies import BoundedMeanPolicy
from balance_bot.warm_start import identify_reference
from balance_bot.terrain_drive import TerrainDriveEnv, TERRAIN_WEIGHTS, STOPPING_CONFIG, ROUTES
from balance_bot.terrain_warm_start import pretrain_terrain
from balance_bot.terrain_benchmark import benchmark_terrain
from balance_bot.stopping_benchmark import benchmark_stopping
from balance_bot.parking_benchmark import benchmark_parking


def make_terrain_worker(worker_threads=1, **env_kwargs):
    """在环境子进程内限制线程数，避免每个进程都创建大量计算线程。"""
    torch.set_num_threads(worker_threads)
    return TerrainDriveEnv(**env_kwargs)


class TerrainCheckpoint(BaseCallback):
    def __init__(self, output, config, every):
        super().__init__()
        self.output, self.config, self.every = output, config, every
        self.previous = 0
        self.best = float("inf")
        self.history = []
        self.episode_results = deque(maxlen=100)

    def record_episode_results(self, infos, dones):
        """与 SB3 的最近 100 回合窗口一致，区分存活、翻倒和越界。"""
        updated = False
        for info, done in zip(infos, dones):
            if done:
                self.episode_results.append((info.get("route", "unknown"),
                                             info.get("termination_reason", "unknown"),
                                             bool(info.get("is_success", False))))
                updated = True
        if not updated:
            return
        results = self.episode_results
        self.logger.record("rollout/survival_rate", sum(row[2] for row in results) / len(results))
        reasons = Counter(row[1] for row in results if not row[2])
        for reason in ("fallen", "out_of_bounds", "nonfinite_state"):
            self.logger.record(f"rollout/failure_{reason}_rate", reasons[reason] / len(results))
        for route in ROUTES:
            episodes = [row for row in results if row[0] == route]
            if episodes:
                self.logger.record(f"rollout/survival_{route}", sum(row[2] for row in episodes) / len(episodes))

    def evaluate_now(self, label=None):
        report, _ = benchmark_terrain(self.model, self.training_env, config=self.config)
        if self.model.observation_space.shape == (30,):
            stopping_report, _ = benchmark_stopping(self.model, self.training_env, self.config)
            report["stopping"] = stopping_report
            report["score"] += stopping_report["score"]
            parking_report, _ = benchmark_parking(self.model, self.training_env, self.config)
            report["parking"] = parking_report
            report["score"] += parking_report["score"]
        report["ppo_steps"] = self.num_timesteps
        folder = self.output / "checkpoints" / (label or f"step_{self.num_timesteps}")
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save(folder / "policy.zip")
        self.training_env.save(folder / "vecnormalize.pkl")
        shutil.copy2(self.output / "run_config.json", folder / "run_config.json")
        (folder / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        row = {"step": self.num_timesteps, "checkpoint": folder.name, "score": report["score"], **report["summary"]}
        self.history.append(row)
        (self.output / "checkpoint_history.json").write_text(json.dumps(self.history, indent=2) + "\n")
        if report["score"] < self.best:
            self.best = report["score"]
            best = self.output / "best"
            best.mkdir(exist_ok=True)
            for name in ("policy.zip", "vecnormalize.pkl", "run_config.json", "benchmark.json"):
                shutil.copy2(folder / name, best / name)
        self.previous = self.num_timesteps
        print("TERRAIN_EVAL " + json.dumps(row), flush=True)

    def _on_step(self):
        self.record_episode_results(self.locals["infos"], self.locals["dones"])
        if self.num_timesteps - self.previous >= self.every:
            self.evaluate_now()
        return True

    def _on_training_end(self):
        if self.num_timesteps != self.previous:
            self.evaluate_now()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/terrain_training")
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=8, help="并行环境子进程数，默认 8")
    parser.add_argument("--torch-threads", type=int, default=4, help="主进程 PyTorch 计算线程数，默认 4")
    parser.add_argument("--worker-threads", type=int, default=1, help="每个环境子进程的 PyTorch 线程数，默认 1")
    parser.add_argument("--warm-updates", type=int, default=15000)
    parser.add_argument("--checkpoint-every", type=int, default=100000)
    parser.add_argument("--control-substeps", type=int, choices=[1, 2, 5], default=1,
                        help="每个动作的 2 ms 物理步数；1=500Hz，5=100Hz")
    parser.add_argument("--preview-weight", type=float, default=1.0)
    parser.add_argument("--approach-boost", type=float, default=0.2)
    parser.add_argument("--entry-kick", type=float, default=0.5)
    parser.add_argument("--forward-limit", type=float, default=1.0)
    parser.add_argument("--turn-limit", type=float, default=1.5)
    parser.add_argument("--forward-rate", type=float, default=3.0, help="前后参考速度每秒最大变化量，m/s²")
    parser.add_argument("--slope-forward-rate", type=float, default=1.0, help="坡面上的参考加速度上限，m/s²")
    parser.add_argument("--turn-rate", type=float, default=6.0, help="转向参考每秒最大变化量，rad/s²")
    parser.add_argument("--brake-rate", type=float, default=12.0, help="减速/刹停参考变化率，m/s²")
    parser.add_argument("--flat-brake-feedback", type=float, default=1.0, help="离线示范的平地零目标速度反馈倍率")
    args = parser.parse_args()
    if min(args.steps, args.warm_updates, args.checkpoint_every) < 1:
        parser.error("steps, warm-updates, checkpoint-every must be positive")
    if min(args.n_envs, args.torch_threads, args.worker_threads) < 1:
        parser.error("n-envs, torch-threads, worker-threads must be positive")
    if not all(math.isfinite(v) for v in (args.preview_weight, args.approach_boost, args.entry_kick)):
        parser.error("Reference parameters must be finite")
    if not (0 <= args.preview_weight <= 2 and 0 <= args.approach_boost <= 1 and 0 <= args.entry_kick <= 2):
        parser.error("Reference parameters are outside their supported ranges")
    if not all(math.isfinite(v) and v > 0 for v in (args.forward_limit, args.turn_limit, args.forward_rate, args.slope_forward_rate, args.turn_rate, args.brake_rate)) or max(args.forward_limit, args.turn_limit) > 1.5:
        parser.error("Speed limits must be in (0, 1.5]; rates must be finite and positive")
    if not math.isfinite(args.flat_brake_feedback) or not 1 <= args.flat_brake_feedback <= 1.4:
        parser.error("--flat-brake-feedback must be in [1, 1.4]")
    if args.output.exists():
        parser.error("Choose a new --output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.torch_threads)
    runtime = {"vec_env": "SubprocVecEnv", "start_method": "spawn", "n_envs": args.n_envs,
               "torch_threads": torch.get_num_threads(), "worker_threads": args.worker_threads}
    print("TERRAIN_RUNTIME " + json.dumps(runtime), flush=True)
    stopping = {**STOPPING_CONFIG, "brake_rate": args.brake_rate}
    probe = ResponsiveDriveEnv(randomize_commands=False)
    try:
        probe.frame_skip = args.control_substeps
        probe.dt = probe.model.opt.timestep * args.control_substeps
        reference = identify_reference(probe)
        probe.reset(options={"pitch": 0})
        reference["total_mass"] = float(mujoco.mj_getTotalmass(probe.model))
        reference["gravity_moment"] = float(reference["total_mass"] * 9.81 *
            (probe.data.subtree_com[probe.chassis_id, 2] - probe.data.qpos[2]))
        reference["preview_weight"] = args.preview_weight
        reference["approach_boost"] = args.approach_boost
        reference["entry_kick"] = args.entry_kick
        reference["entry_threshold"] = 0.032
        reference["command_limits"] = [args.forward_limit, args.turn_limit]
        reference["stopping"] = stopping
        reference["flat_brake_gain_scale"] = args.flat_brake_feedback
        reference["static_actual_slope"] = True
        config = probe.config
        config["weights"] = dict(TERRAIN_WEIGHTS)
    finally:
        probe.close()
    dt = 0.002 * args.control_substeps
    gamma, gae = 0.995 ** (dt / 0.01), 0.95 ** (dt / 0.01)
    env = VecNormalize(make_vec_env(make_terrain_worker, n_envs=args.n_envs, seed=args.seed,
                        vec_env_cls=SubprocVecEnv, vec_env_kwargs={"start_method": "spawn"},
                        env_kwargs={"worker_threads": args.worker_threads, "frame_skip": args.control_substeps,
                                    "command_limits": [args.forward_limit, args.turn_limit],
                                    "command_rates": [args.forward_rate, args.turn_rate], "stopping": stopping,
                                    "slope_forward_rate": args.slope_forward_rate},
                        monitor_kwargs={"info_keywords": ("route", "termination_reason", "is_success")},
                        monitor_dir=str(args.output / "monitor")), norm_obs=True, norm_reward=True, gamma=gamma)
    try:
        model = PPO(BoundedMeanPolicy, env, device="cpu", seed=args.seed, verbose=1,
                    n_steps=1024 if args.control_substeps == 1 else 256,
                    batch_size=1024 if args.control_substeps == 1 else 512,
                    n_epochs=5, gamma=gamma, gae_lambda=gae,
                    learning_rate=lambda progress: 2e-7 + 1.8e-6 * progress,
                    policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}, "log_std_init": -5.0},
                    tensorboard_log=str(args.output / "logs"))
        metadata = {"profile": "terrain", "environment": config, "observation_shape": [30], "seed": args.seed,
                    "episode_boundary": "distance from episode spawn position",
                    "runtime": runtime,
                    "command_limits": [args.forward_limit, args.turn_limit], "scene": "terrain",
                    "command_rates": [args.forward_rate, args.turn_rate],
                    "slope_forward_rate": args.slope_forward_rate,
                    "stopping": stopping,
                    "frame_skip": args.control_substeps, "control_hz": round(1 / dt),
                    "algorithm": {"warm_start": True, "online_reference_controller": False,
                                  "gamma": gamma, "gae_lambda": gae,
                                  "learning_rate": [2e-6, 2e-7], "log_std_init": -5, "net_arch": [128, 128]}}
        pretraining = pretrain_terrain(model, env, reference, args.seed, args.warm_updates)
        metadata["warm_start"] = {"reference": reference, **pretraining}
        (args.output / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        callback = TerrainCheckpoint(args.output, config, args.checkpoint_every)
        callback.init_callback(model)
        callback.evaluate_now("warm_start")
        model.learn(total_timesteps=args.steps, callback=callback, log_interval=10)
        model.save(args.output / "policy.zip")
        env.save(args.output / "vecnormalize.pkl")
        print(f"Best checkpoint: {args.output / 'best'}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
