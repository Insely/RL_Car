"""检查新制动/位置保持状态以及保留的碰撞、翻倒处罚，不训练策略。"""

import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from balance_bot.terrain_drive import TerrainDriveEnv


def main():
    env = TerrainDriveEnv(frame_skip=1, command_limits=[1, 1.5], command_rates=[3, 6],
                          stopping={}, randomize_commands=False)
    try:
        check_env(env, warn=True, skip_render_check=True)
        env.reset(seed=42, options={"route": "flat", "pitch": 0, "command": (0, 0)})
        env.data.qvel.fill(0)
        mujoco.mj_forward(env.model, env.data)
        for _ in range(60):
            obs, _, _, _, info = env.step(np.zeros(2))
        assert obs.shape == (30,) and info["hold_active"]
        anchor = env._stop_anchor.copy()
        env.data.qpos[0] += 0.01  # 仅测试：模拟被推离停稳位置。
        mujoco.mj_forward(env.model, env.data)
        assert env._observation()[27] > 0.009
        env.step(np.zeros(2))
        np.testing.assert_array_equal(env._stop_anchor, anchor)
        assert env.data.qpos[0] > anchor[0] + 0.009  # 没有直接冻结/纠正物理位置。

        env.set_command(1, 0)
        env._filtered_command[0] = 1
        env.set_command(0, 0)
        env.step(np.zeros(2))
        np.testing.assert_allclose(env._filtered_command[0], 0.976, atol=1e-6)
        print("PASS: 30 observations; holds a fixed stop target without teleporting; brake rate 12 m/s²")

        env.reset(seed=42, options={"pitch": 0, "command": (0, 0)})
        env.data.qpos[:3] = [2.151, 0, 0.0302]
        env.data.qpos[3:7] = [1, 0, 0, 0]
        env.data.qvel.fill(0)
        mujoco.mj_forward(env.model, env.data)
        info = env._info()
        assert info["body_contact"], "Expected battery/platform contact"
        free = dict(info, body_contact=False)
        np.testing.assert_allclose(env._reward(info, np.zeros(2), np.zeros(2)) -
                                   env._reward(free, np.zeros(2), np.zeros(2)), -10)
        _, _, terminated, _, info = env.step(np.zeros(2))
        assert not terminated and info["body_contact"]

        angle = np.deg2rad(45)
        env.data.qpos[:3] = [0, -5, 0.04]
        env.data.qpos[3:7] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        env.data.qvel.fill(0)
        mujoco.mj_forward(env.model, env.data)
        _, reward, terminated, _, info = env.step(np.zeros(2))
        assert terminated and info["termination_reason"] == "fallen"
        ordinary = env._reward(info, np.zeros(2), np.zeros(2))
        np.testing.assert_allclose(reward, ordinary - 50, atol=1e-6)
        print("PASS: collision penalty remains -10; collision alone does not terminate; falling costs an additional -50")
    finally:
        env.close()


if __name__ == "__main__":
    main()
