"""验证高速地形环境、键盘范围及旧模型兼容性，不训练策略。"""

import numpy as np
from glfw import KEY_UP, KEY_LEFT, KEY_SPACE
from stable_baselines3.common.env_checker import check_env

from balance_bot.terrain_drive import TerrainDriveEnv, ROUTES
from balance_bot.commands import KeyboardCommands


def main():
    env = TerrainDriveEnv(randomize_commands=False)
    try:
        check_env(env, warn=True, skip_render_check=True)
        for route, (_, _, height, _, _) in ROUTES.items():
            first, _ = env.reset(seed=123, options={"route": route, "command": (0.5, 0.8)})
            second, _ = env.reset(seed=123, options={"route": route, "command": (0.5, 0.8)})
            np.testing.assert_array_equal(first, second)
            assert first.shape == (25,) and np.isfinite(first).all()
            np.testing.assert_allclose(first[13:15], [1, 1], atol=1e-7)
            np.testing.assert_allclose(env.data.qpos[2], height, atol=1e-7)
        position = env.data.qpos.copy()
        env.set_command(-0.5, -0.8)
        np.testing.assert_array_equal(position, env.data.qpos)
        for invalid in ((0.51, 0), (0, 0.81)):
            try:
                env.set_command(*invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid command accepted")
        print("PASS: 25-observation Gym/SB3 API; route reset deterministic; +/-0.5 m/s and +/-0.8 rad/s limits")
    finally:
        env.close()
    keys = KeyboardCommands()
    keys(KEY_UP)
    keys(KEY_LEFT)
    np.testing.assert_allclose(keys.drain([0, 0]), [1.0, 1.5])
    keys(KEY_SPACE)
    np.testing.assert_array_equal(keys.drain([0.5, 0.8]), [0, 0])
    print("PASS: keyboard defaults 1 m/s and 1.5 rad/s; Space stops")
    fast = TerrainDriveEnv(frame_skip=1, randomize_commands=False)
    try:
        fast.reset(seed=42)
        assert fast.dt == 0.002 and fast.max_episode_steps == 5000
        for _ in range(10):
            _, _, _, _, info = fast.step(np.zeros(2))
        np.testing.assert_allclose(info["elapsed_seconds"], 0.02)
        print("PASS: 500 Hz control uses 2 ms physical steps; default episode still lasts 10 seconds")
    finally:
        fast.close()
    high = TerrainDriveEnv(frame_skip=1, command_limits=[1.5, 1.5], command_rates=[3, 6], randomize_commands=False)
    try:
        obs, _ = high.reset(seed=42, options={"pitch": 0, "command": (1.5, 1.5)})
        assert obs.shape == (27,)
        np.testing.assert_allclose(obs[13:15], [0, 0])
        np.testing.assert_allclose(obs[25:27], [1, 1])
        for _ in range(10):
            obs, _, _, _, info = high.step(np.zeros(2))
        np.testing.assert_allclose(high._filtered_command, [0.06, 0.12], atol=1e-6)
        assert info["target_forward"] == 1.5 and info["filtered_target_forward"] < 0.061
        assert abs(info["forward_velocity"]) < 0.1  # 指令平滑不会直接写入真实速度。
        print("PASS: 27-observation high-speed profile; requested/filtered targets observable; acceleration rates enforced")
    finally:
        high.close()

    boundary = TerrainDriveEnv(frame_skip=1, command_limits=[1, 1.5], randomize_commands=False)
    try:
        # 平地出生在 Y=-5；世界坐标 x=9 仍在出生点的 10 m 活动半径内。
        boundary.reset(seed=42, options={"route": "flat", "pitch": 0})
        np.testing.assert_allclose(boundary._info()["distance"], 0, atol=1e-12)
        boundary.data.qpos[0] += 9
        _, _, ended, _, info = boundary.step(np.zeros(2))
        assert not ended, info
        boundary.data.qpos[0] = boundary._episode_origin[0] + 10.1
        _, _, ended, _, info = boundary.step(np.zeros(2))
        assert ended and info["termination_reason"] == "out_of_bounds", info
        # 平移整个出生点不能改变允许的活动半径。
        boundary.reset(seed=42, options={"route": "flat", "pitch": 0, "spawn_offset": (30, -20, 0)})
        _, _, ended, _, info = boundary.step(np.zeros(2))
        assert not ended and info["distance"] < 0.001, info
        print("PASS: 10 m boundary is relative to each route's spawn; genuine out-of-bounds still terminates")
    finally:
        boundary.close()

    gentle = TerrainDriveEnv(frame_skip=1, command_limits=[1, 1.5], command_rates=[3, 6],
                             slope_forward_rate=1, stopping={}, randomize_commands=False)
    try:
        gentle.reset(seed=42, options={"route": "slope_start", "pitch": 0, "command": (1, 0)})
        _, _, _, _, info = gentle.step(np.zeros(2))
        np.testing.assert_allclose(info["filtered_target_forward"], 0.002, atol=1e-7)
        gentle.reset(seed=42, options={"route": "flat", "pitch": 0, "command": (1, 0)})
        _, _, _, _, info = gentle.step(np.zeros(2))
        np.testing.assert_allclose(info["filtered_target_forward"], 0.006, atol=1e-7)
        for route in ("platform_hold", "step_hold", "slope_start"):
            gentle.reset(seed=42, options={"route": route, "pitch": 0})
            assert gentle.command[0] == 0 and not gentle._info()["body_contact"]
        print("PASS: slope start uses 1 m/s² reference ramp; flat acceleration remains 3 m/s²; new parked spawns are valid")
    finally:
        gentle.close()


if __name__ == "__main__":
    main()
