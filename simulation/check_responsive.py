"""检查改进版接口、坐标不变性和动作滤波，不启动训练。"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "runs/.matplotlib"))

import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from balance_bot import DriveBotEnv, ResponsiveDriveEnv


def main():
    env = ResponsiveDriveEnv(randomize_commands=False)
    original = DriveBotEnv(randomize_commands=False)
    try:
        check_env(env, warn=True, skip_render_check=True)
        np.testing.assert_array_equal(env.model.body_mass, original.model.body_mass)
        np.testing.assert_array_equal(env.model.body_inertia, original.model.body_inertia)
        np.testing.assert_array_equal(env.model.actuator_gear, original.model.actuator_gear)
        first, _ = env.reset(seed=123, options={"pitch": 0, "command": (0.1, 0.5)})
        second, _ = env.reset(seed=123, options={"pitch": 0, "command": (0.1, 0.5)})
        np.testing.assert_array_equal(first, second)
        assert first.shape == (15,)
        # 初始速度沿车头，旋转到世界另一方向后，策略看到的局部状态应相同。
        env.data.qvel[0] = 0.1
        mujoco.mj_forward(env.model, env.data)
        before = env._observation()
        env.data.qpos[0:2] = [3, 2]
        env.data.qpos[3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        env.data.qvel[0:3] = [0, 0.1, 0]
        mujoco.mj_forward(env.model, env.data)
        np.testing.assert_allclose(env._observation(), before, atol=1e-7)
        env.reset(seed=123, options={"pitch": 0, "command": (0, 0)})
        env.step(np.array([0.2, -0.2], dtype=np.float32))
        np.testing.assert_allclose(env.data.ctrl, [0.1, -0.1], atol=1e-7)
        env.step(np.array([0.2, -0.2], dtype=np.float32))
        np.testing.assert_allclose(env.data.ctrl, [0.15, -0.15], atol=1e-7)
        print("PASS: responsive API, deterministic reset, body-frame invariance, action filter; physical model unchanged")
    finally:
        env.close()
        original.close()


if __name__ == "__main__":
    main()
