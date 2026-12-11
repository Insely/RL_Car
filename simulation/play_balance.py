"""播放入口：加载已有策略控制小车，也可观察无控制或随机控制。

原生窗口键盘行驶：python play_balance.py --policy policies/v59b --scene terrain --keyboard
不弹窗口测试：python play_balance.py --policy policies/v59b --headless --episodes 1

本文件只预测动作并执行，不更新策略网络。macOS 弹出窗口时使用 mjpython。
"""

import argparse
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))

import numpy as np

from balance_bot import BalanceBotEnv, DriveBotEnv
from balance_bot.commands import KeyboardCommands
from balance_bot.policy import environment_factory


def main():
    """读取参数、加载策略，然后重复“观察 → 预测 → 执行 → 显示”。"""
    parser = argparse.ArgumentParser(description=__doc__)
    # policy 是保存策略的目录；不提供时使用下面的 zero 或 random 对照控制。
    parser.add_argument("--policy", type=Path, help="Training output directory")
    parser.add_argument("--controller", choices=["zero", "random"], default="zero")
    # store_true 表示开关：命令中写了 --headless，args.headless 就是 True。
    parser.add_argument("--headless", action="store_true", help="Evaluate without opening a window")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=30, help="Maximum GUI viewing time")
    parser.add_argument("--render-fps", type=float, default=30,
                        help="窗口最大同步帧率，与策略控制频率独立；默认 30")
    parser.add_argument("--timing", action="store_true", help="每两秒打印仿真/现实时间与实时倍率，1x 表示实时")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--scene", choices=["flat", "terrain"],
                        help="flat: 原平地；terrain: 高台、两级台阶、17度上坡及独立落差坡")
    parser.add_argument("--route", choices=["flat", "uphill", "downhill", "jump", "stairs_down", "platform_hold", "step_hold", "slope_start"],
                        help="地形策略的出生路线；不提供时从原点出发")
    # 指定策略时，程序优先根据它的输入维度判断任务类型。
    parser.add_argument("--task", choices=["balance", "drive"], help="Inferred from policy when provided")
    parser.add_argument("--keyboard", action="store_true", help="Arrow keys set targets; Space stops, X straight")
    # forward 正/负表示前进/后退；turn 正/负表示左转/右转。
    parser.add_argument("--forward", type=float, default=0.0, help="Target body-forward speed in m/s")
    parser.add_argument("--turn", type=float, default=0.0, help="Target left-positive yaw rate in rad/s")
    args = parser.parse_args()
    if args.episodes < 1 or args.seconds <= 0:
        parser.error("--episodes and --seconds must be positive")
    if not np.isfinite([args.seconds, args.render_fps]).all() or not 1 <= args.render_fps <= 120:
        parser.error("--seconds must be finite; --render-fps must be between 1 and 120")
    if not np.isfinite([args.forward, args.turn]).all() or abs(args.forward) > 1.5 or abs(args.turn) > 1.5:
        parser.error("Command limits: --forward +/-1.5 m/s, --turn +/-1.5 rad/s; also limited by the loaded policy")
    # 键盘输入来自 MuJoCo 窗口，需要窗口，也需要能接收目标指令的策略。
    if args.keyboard and (args.headless or not args.policy):
        parser.error("--keyboard requires a trained drive policy and a GUI window")
    model = None
    task = args.task
    if args.policy:
        import torch
        from stable_baselines3 import PPO

        # 小网络逐步推理使用单线程，避免多线程调度消耗控制周期。
        torch.set_num_threads(1)
        policy_path = args.policy / "policy.zip"
        stats_path = args.policy / "vecnormalize.pkl"
        if not policy_path.is_file() or not stats_path.is_file():
            parser.error("Policy directory must contain policy.zip AND vecnormalize.pkl")
        # 加载的是已经训练好的网络；load 不会开始训练。
        model = PPO.load(policy_path, device="cpu")
        shape = model.observation_space.shape
        if shape not in ((17,), (19,), (15,), (24,), (25,), (27,), (30,), (80,), (160,), (180,), (220,), (440,), (460,)):
            parser.error(f"Unsupported policy observation shape: {shape}")
        # 基础平衡 17 项、原行驶 19 项、平地改进版 15 项、地形版 25 项。
        inferred = "drive" if shape in ((19,), (15,), (24,), (25,), (27,), (30,), (80,), (160,), (180,), (220,), (440,), (460,)) else "balance"
        if task is not None and task != inferred:
            parser.error(f"Policy was trained for {inferred}, not {task}")
        task = inferred
    # 没明确给任务、也没加载策略时，根据有没有行驶指令选择环境。
    task = task or ("drive" if args.keyboard or args.forward or args.turn else "balance")
    terrain_policy = model is not None and model.observation_space.shape in ((24,), (25,), (27,), (30,))
    proprio_policy = model is not None and model.observation_space.shape in ((80,), (160,), (180,), (220,), (440,), (460,))
    if args.route and not (terrain_policy or proprio_policy):
        parser.error("--route requires a terrain or proprio policy")
    scene = args.scene or ("terrain" if terrain_policy or (args.route and args.route != "flat") else "flat")
    if (terrain_policy or proprio_policy) and scene == "terrain" and args.route is None:
        # 默认对准上坡入口，避免从两条路线之间直行撞到高台立面。
        args.route = "uphill"
    if args.route and args.route != "flat" and scene != "terrain":
        parser.error("Terrain routes require --scene terrain")
    if task != "drive" and (args.keyboard or args.forward or args.turn):
        parser.error("Directional control needs a drive policy; train with --task drive")
    # 原生窗口把按键放进队列；目标在点按后保持，空格归零。
    keys = KeyboardCommands() if args.keyboard else None
    env_kwargs = {"render_mode": None if args.headless else "human", "key_callback": keys,
                  "scene": scene}
    # 播放时关闭随机指令，使用启动参数或键盘给定的目标。
    factory = environment_factory(args.policy, model.observation_space.shape) if model is not None else (DriveBotEnv if task == "drive" else BalanceBotEnv)
    env = factory(randomize_commands=False, **env_kwargs) if task == "drive" else factory(**env_kwargs)
    if terrain_policy and args.route == "flat" and model.observation_space.shape in ((27,), (30,)):
        import mujoco
        env._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        env._camera.distance = 2.0
    normalizer = None
    episode_wall_start = None
    try:
        if keys:
            # 按实际控制周期计算，不让 500 Hz 策略意外在 24 秒时超时重置。
            env.max_episode_steps = max(env.max_episode_steps, int(args.seconds / env.dt) + 1)
        if task == "drive":
            if np.any(np.abs([args.forward, args.turn]) > env.command_limits + 1e-7):
                parser.error(f"Loaded policy command limits: {env.command_limits.tolist()}")
            if keys:
                keys.forward_speed = min(keys.forward_speed, float(env.command_limits[0]))
                keys.turn_speed = min(keys.turn_speed, float(env.command_limits[1]))
        if args.policy:
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

            # lambda: env 是一个无参数小函数，返回刚创建的环境。
            # DummyVecEnv 把单个环境包成向量环境，以便加载配套 VecNormalize。
            normalizer = VecNormalize.load(stats_path, DummyVecEnv([lambda: env]))
            # 这里只使用训练时保存的均值/方差，不边播放边改变观测缩放方式。
            normalizer.training = False
            normalizer.norm_reward = False
        if keys:
            print(f"请点击 MuJoCo 窗口。点按 ↑/↓：设定前进/后退 {keys.forward_speed:g} m/s；"
                  f"点按 ←/→：设定左转/右转 {keys.turn_speed:g} rad/s。"
                  "松开后目标保持；空格：全部归零；X：取消转向。", flush=True)
        # monotonic 记录现实中经过的时间；env.dt 则是一次控制对应的仿真时间。
        started = time.monotonic()
        for episode in range(args.episodes):
            # 每个新回合重新设置初始目标；发生倒下等情况后也回到这个目标。
            if keys:
                keys.clear()
            command_at_reset = (0.0, 0.0) if keys else (args.forward, args.turn)
            options = {"command": command_at_reset} if task == "drive" else None
            if args.route:
                options["route"] = args.route
            obs, _ = env.reset(seed=args.seed + episode, options=options)
            env.action_space.seed(args.seed + episode)
            total_reward = 0.0
            if not args.headless:
                # 窗口初始化不计入本回合的实时倍率；先显示初始状态。
                env.render()
                episode_wall_start = time.monotonic()
                next_step_at = episode_wall_start
                next_render_at = episode_wall_start + 1 / args.render_fps
                next_timing_at = episode_wall_start + 2
            while True:
                if not args.headless:
                    now = time.monotonic()
                    if now - started >= args.seconds or not env.viewer_running:
                        return
                    # 500 Hz 控制不等于窗口也要同步 500 Hz。原生 sync 可能等待一帧。
                    # 落后于仿真时钟时先计算控制步，避免连续绘图拖成慢放。
                    if now >= next_render_at and now <= next_step_at + env.dt:
                        env.render()
                        next_render_at = now + 1 / args.render_fps
                if keys:
                    # 处理原生窗口传来的点按事件；没有新按键时保持目标。
                    # 必须在下面 model.predict 之前做，策略才能看到新指令。
                    command = keys.drain(env.command)
                    if command is not None:
                        obs = env.set_command(*command)
                        print(f"Target: forward={command[0]:+.2f} m/s, turn={command[1]:+.2f} rad/s", flush=True)
                if normalizer is not None:
                    # obs 原本是一维数组；[None, :] 增加“第几个环境”这一维。
                    # 先按训练统计缩放观测，再交给策略预测。
                    action, _ = model.predict(normalizer.normalize_obs(obs[None, :]), deterministic=True)
                    # 预测结果形如 [[左轮指令, 右轮指令]]，取出单个环境的那一项。
                    # 上面的 _ 是不使用的返回值，通常是循环网络的内部状态。
                    action = action[0]
                else:
                    # zero 给两轮零扭矩；random 从动作空间随机取两个数。
                    action = np.zeros(2, dtype=np.float32) if args.controller == "zero" else env.action_space.sample()
                # 这一步才让小车运动；新的 obs 将用于下一轮策略预测。
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if not args.headless:
                    now = time.monotonic()
                    if args.timing and now >= next_timing_at:
                        wall_seconds = now - episode_wall_start
                        print(f"Playback: sim={info['elapsed_seconds']:.2f}s, wall={wall_seconds:.2f}s, "
                              f"real-time={info['elapsed_seconds'] / wall_seconds:.2f}x", flush=True)
                        next_timing_at = now + 2
                    # 用累计截止时间调度；窗口偶尔阻塞后，可以补算控制步追上时钟。
                    # 不修改 env.dt、动作或物理速度，只减少不必要的绘图等待。
                    next_step_at += env.dt
                    remaining = next_step_at - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
                if terminated or truncated:
                    print(f"Episode {episode + 1}: {info['elapsed_seconds']:.2f}s, "
                          f"return={total_reward:.2f}, end={info['termination_reason']}", flush=True)
                    if not args.headless:
                        time.sleep(0.4)
                    break
    finally:
        if args.timing and episode_wall_start is not None:
            wall_seconds = max(time.monotonic() - episode_wall_start, 1e-9)
            sim_seconds = env._steps * env.dt
            print(f"Playback final: sim={sim_seconds:.2f}s, wall={wall_seconds:.2f}s, "
                  f"real-time={sim_seconds / wall_seconds:.2f}x", flush=True)
        # wrapper.close() 会连同里面的 env 一起关闭，避免重复创建窗口资源。
        if normalizer is not None:
            normalizer.close()
        else:
            env.close()


# 只有直接运行这个文件时才进入播放主循环。
if __name__ == "__main__":
    main()
