"""行驶接口检查，不训练策略，也不保证策略已经学会行驶。

运行：python check_drive.py
检查目标是否进入观测、前后左右的符号是否正确，以及键盘如何更新目标。
测试中直接设置位置和速度，是为了检查公式，不是给实际控制添加辅助能力。
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "runs" / ".matplotlib"))

import mujoco
from glfw import KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SPACE, KEY_UP, KEY_X
import numpy as np
from stable_baselines3.common.env_checker import check_env

from balance_bot import DriveBotEnv
from balance_bot.commands import KeyboardCommands


def main():
    env = DriveBotEnv()
    try:
        # 先检查 Gymnasium/SB3 接口，再确认相同种子能得到相同的初始观测。
        check_env(env, warn=True, skip_render_check=True)
        first, _ = env.reset(seed=123)
        second, _ = env.reset(seed=123)
        np.testing.assert_array_equal(first, second)
        assert first.shape == (19,)
        print("PASS: drive Gymnasium/SB3 API, 19 observations, deterministic reset")

        env.reset(seed=123, options={"pitch": 0, "command": (0.1, 0.5)})
        # copy() 保存一份独立副本，否则直接引用的数组会随仿真状态一起改变。
        state = env.data.qpos.copy(), env.data.qvel.copy()
        obs = env.set_command(-0.2, -0.75)
        # 观测末两项应为 [-0.2/0.25, -0.75/1.0]。
        np.testing.assert_allclose(obs[-2:], [-0.8, -0.75])
        np.testing.assert_array_equal(env.data.qpos, state[0])
        np.testing.assert_array_equal(env.data.qvel, state[1])
        # 越界指令和无效数值应报 ValueError；正常捕获错误表示这一检查通过。
        for command in ((1, 0), (0, 2), (float("nan"), 0)):
            try:
                env.set_command(*command)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Invalid command accepted: {command}")
        print("PASS: commands enter observations, reject invalid values, never teleport the robot")

        env.reset(seed=123, options={"pitch": 0, "command": (0.15, 0.75)})
        # 把车头转到世界 +Y 方向：此时沿世界 +Y 运动仍应被识别为“前进”。
        env.data.qpos[3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        env.data.qvel.fill(0)
        env.data.qvel[1] = 0.15
        env.data.qvel[5] = 0.75  # 在这个直立姿态下，设置正的转向角速度。
        mujoco.mj_forward(env.model, env.data)
        info = env._info()
        np.testing.assert_allclose([info["forward_velocity"], info["yaw_rate"]], [0.15, 0.75], atol=1e-10)
        # 运动状态不变，只将目标改成相反方向，前一种目标应获得更高评分。
        correct = env._reward(info, np.zeros(2), np.zeros(2))
        env.set_command(-0.15, -0.75)
        wrong = env._reward(env._info(), np.zeros(2), np.zeros(2))
        assert correct > wrong + 1.0
        print("PASS: forward/left signs are body-relative and matching commands earns more reward")

        env.reset(seed=123, options={"pitch": 0})
        # 把换指令的时间提前到下一步，避免为了检查而等待完整 2～4 秒。
        env._next_command_step = 1
        obs, *_ = env.step(np.zeros(2))
        np.testing.assert_allclose(obs[-2:], env.command / env.command_limits)
        env.set_command(0.2, -0.5)  # 手动模式应保持指令，不再自动随机替换。
        env._next_command_step = 1
        env.step(np.zeros(2))
        np.testing.assert_allclose(env.command, [0.2, -0.5])
        env.reset(seed=123, options={"pitch": 0})
        # 行驶任务允许超出平衡任务原来的 1 米范围。
        env.data.qpos[0] = 1.1
        mujoco.mj_forward(env.model, env.data)
        _, _, terminated, _, _ = env.step(np.zeros(2))
        assert not terminated
        print("PASS: automatic command updates, manual override, and driving beyond the old 1 m boundary")
    finally:
        env.close()

    # 模拟原生窗口只给按键编号的回调，不假设存在松开事件。
    # 测试显式指定速度，不影响你在构造函数中设置的默认速度。
    keys = KeyboardCommands(forward_speed=0.1, turn_speed=0.25)
    keys(KEY_UP)
    keys(KEY_LEFT)
    command = keys.drain((0, 0))
    np.testing.assert_allclose(command, [0.1, 0.25])
    # 没有新按键时保持目标；即使重复收到同一个键，也不累加速度。
    for _ in range(20):
        keys(KEY_UP)
    assert keys.drain(command) is None
    assert keys.drain(command) is None
    # 不映射 WASD。
    for key in "WASDwasd":
        keys(ord(key))
    assert keys.drain(command) is None
    keys(KEY_DOWN)
    keys(KEY_RIGHT)
    command = keys.drain(command)
    np.testing.assert_allclose(command, [-0.1, -0.25])
    keys(KEY_X)
    command = keys.drain(command)
    np.testing.assert_allclose(command, [-0.1, 0])
    keys(KEY_SPACE)
    command = keys.drain(command)
    np.testing.assert_allclose(command, [0, 0])
    assert keys.drain(command) is None
    keys(KEY_UP)
    keys.clear()  # 新回合开始时丢弃旧回合还在排队的按键。
    assert keys.drain((0, 0)) is None
    print("PASS: native key callback, persistent targets, no auto-acceleration, straightening and Space stop")


if __name__ == "__main__":
    main()
