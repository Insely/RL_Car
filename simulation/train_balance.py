"""训练入口：创建小车环境，用 PPO 训练策略，再保存并测试。

只练平衡：python train_balance.py --task balance --steps 100000
学习行驶：python train_balance.py --task drive --steps 100000
改进版：python train_balance.py --task drive --profile responsive --steps 50000 --checkpoint-every 10000 --output runs/drive_retrained

阅读顺序：命令行参数 → 创建环境 → 创建 PPO → learn 训练 → 保存 → 评估。
策略是“观测输入、轮子指令输出”的神经网络；此文件不定义小车的机械结构。
"""

import argparse
import json
import os
from pathlib import Path
from functools import partial

# 项目目录由脚本自身的位置确定；缓存放到项目 runs 中。
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecNormalize

from balance_bot import BalanceBotEnv, DriveBotEnv, ResponsiveDriveEnv


def main():
    """命令行运行时的主流程；定义函数本身不会立即开始训练。"""
    # argparse 把终端参数转换为 args.task、args.steps 等 Python 变量。
    parser = argparse.ArgumentParser(description=__doc__)
    # balance：只保持平衡；drive：同时跟随前后速度和转向指令。
    parser.add_argument("--task", choices=["balance", "drive"], default="balance")
    parser.add_argument("--profile", choices=["baseline", "responsive"], default="baseline")
    parser.add_argument("--responsive-config", type=Path, help="Optional JSON overrides for responsive environment")
    parser.add_argument("--checkpoint-every", type=int, default=25000)
    # steps 是所有环境合计的交互步数，不是回合数，也不是网络更新次数。
    parser.add_argument("--steps", type=int)
    # seed 用于重复实验时控制随机数；output 是本次实验的保存目录。
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 50_000 if args.profile == "responsive" else 100_000
    if args.output is None:
        args.output = ROOT / "runs" / ("drive_responsive" if args.profile == "responsive" else f"{args.task}_ppo")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.profile == "responsive" and args.task != "drive":
        parser.error("--profile responsive requires --task drive")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    # 防止本次训练意外覆盖已保存的策略和它配套的归一化统计。
    if (args.output / "policy.zip").exists() or (args.output / "vecnormalize.pkl").exists():
        parser.error("Output already contains a trained model; choose another --output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # 限制 PyTorch 在本进程中使用的 CPU 计算线程数。
    env_class = DriveBotEnv if args.task == "drive" else BalanceBotEnv
    responsive = args.profile == "responsive"
    if responsive:
        overrides = json.loads(args.responsive_config.read_text()) if args.responsive_config else None
        probe = ResponsiveDriveEnv(config=overrides)
        settings = probe.config
        probe.close()
        env_class = partial(ResponsiveDriveEnv, config=settings)
        (args.output / "run_config.json").write_text(json.dumps({
            "profile": "responsive", "environment": settings,
            "observation_shape": [15], "seed": args.seed,
            "algorithm": {"learning_rate_start": 3e-6, "learning_rate_end": 3e-7,
                          "use_sde": False, "n_epochs": 5,
                          "gamma": 0.995, "norm_reward": True,
                          "log_std_init": -4.5, "linear_actor": False,
                          "exploration": "gaussian", "warm_start": True},
        }, indent=2) + "\n")
    # 创建 4 个独立环境，收集更多回合数据。默认在同一个进程中依次推进。
    # monitor 记录每回合奖励与长度；VecNormalize 包在外面，缩放策略收到的观测。
    # 观测中的米、角速度等量级不同，缩放所需的均值和方差也要随策略保存。
    env = VecNormalize(
        make_vec_env(env_class, n_envs=4, seed=args.seed,
                     monitor_dir=str(args.output / "monitor")),
        norm_obs=True, norm_reward=responsive,
        gamma=0.995 if responsive else 0.99,
    )
    evaluation = None
    try:
        extra = {}
        if responsive:
            # 在热启动后使用小幅高斯探索；限制动作均值，避免卡在极限扭矩。
            extra = {"use_sde": False, "policy_kwargs": {"log_std_init": -4.5, "squash_output": False}}
        policy_class = "MlpPolicy"
        if responsive:
            from balance_bot.policies import BoundedMeanPolicy

            policy_class = BoundedMeanPolicy
        # PPO 是训练算法；MlpPolicy 表示使用全连接神经网络。
        # device="cpu" 表示使用 CPU；verbose=1 表示在终端显示训练日志。
        model = PPO(
            policy_class, env, device="cpu", seed=args.seed, verbose=1,
            # 每个环境先收集 512 步：4 个环境合计 2048 步后，再更新网络。
            # 每个小批次取 256 条样本；基线训练 10 遍，改进版训练 5 遍。
            n_steps=512, batch_size=256, n_epochs=5 if responsive else 10,
            # 热启动后小步微调：从 0.000003 降至 0.0000003。
            # 基线仍保留原来的固定学习率 0.0003。
            learning_rate=(lambda progress: 3e-7 + 2.7e-6 * progress) if responsive else 3e-4,
            # gamma 是未来奖励的折扣系数；gae_lambda 用于计算动作优势估计。
            # “优势”用来衡量一个动作相比当前策略的一般表现好多少。
            gamma=0.995, gae_lambda=0.95,
            tensorboard_log=str(args.output / "logs"),
            **extra,
        )
        # 真正开始训练：内部反复预测动作、推进环境、收集反馈并更新网络。
        # 数据按完整批次收集，实际步数可能略多于请求值；每 10 轮收集输出日志。
        callback = None
        if responsive:
            from balance_bot.training import CommandCheckpoint

            callback = CommandCheckpoint(args.output, env_class, every=args.checkpoint_every)
        if responsive:
            from balance_bot.warm_start import identify_reference, pretrain_policy

            reference_env = env_class(randomize_commands=False)
            try:
                reference = identify_reference(reference_env)
            finally:
                reference_env.close()
            pretraining = pretrain_policy(model, env, reference, seed=args.seed)
            metadata = json.loads((args.output / "run_config.json").read_text())
            metadata["warm_start"] = {"reference": reference, **pretraining}
            metadata["algorithm"].update({"learning_rate_start": 3e-6, "learning_rate_end": 3e-7,
                                           "freeze_normalization_after_calibration": True})
            (args.output / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        model.learn(total_timesteps=args.steps, log_interval=10, callback=callback)
        # 两个文件要配套使用：一个保存网络，一个保存输入观测的缩放统计。
        model.save(args.output / "policy.zip")
        env.save(args.output / "vecnormalize.pkl")

        # 另建环境测试训练结果，不继续在训练环境中收集学习数据。
        # seed=1000 与训练种子分开，检查策略面对另一组初始状态的表现。
        evaluation = VecNormalize.load(
            args.output / "vecnormalize.pkl", make_vec_env(env_class, n_envs=1, seed=1000)
        )
        evaluation.training = False  # 冻结观测统计；这不是把策略切换为重新学习。
        evaluation.norm_reward = False
        # 测试 10 回合。deterministic=True 表示预测时不额外随机采样动作。
        # rewards 是各回合累计奖励，lengths 是各回合的控制步数。
        rewards, lengths = evaluate_policy(
            model, evaluation, n_eval_episodes=10, deterministic=True,
            return_episode_rewards=True,
        )
        # 将测试结果转成普通列表和数值，写为便于查看的 JSON 文本。
        # 每个控制步 0.01 秒，所以平均步数 × 0.01 得到平均持续时间。
        report = {
            "task": args.task,
            "seed": args.seed, "evaluation_seed": 1000,
            "training_steps": model.num_timesteps,
            "episode_returns": [float(x) for x in rewards],
            "episode_lengths": [int(x) for x in lengths],
            "mean_survival_seconds": sum(lengths) / len(lengths) * 0.01,
            "episode_limit_seconds": 10.0,
        }
        (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        print(f"Saved policy and observation statistics to {args.output.resolve()}")
    finally:
        # 无论正常结束还是中途报错，都执行资源清理。
        env.close()
        if evaluation is not None:
            evaluation.close()


# 直接运行本文件时执行 main()；被其他文件 import 时不自动训练。
if __name__ == "__main__":
    main()
