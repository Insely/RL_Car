"""检查地形的实际表面、坡度、碰撞和高台上的终止判定，不训练策略。

python check_terrain.py --render 可额外生成场景全景图。
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from balance_bot import ResponsiveDriveEnv


def surface(env, x, y):
    """从上方向下发射射线，读取编译后真正可碰撞几何的顶面高度。"""
    geom_id = np.array([-1], dtype=np.int32)
    normal = np.zeros(3)
    distance = mujoco.mj_ray(
        env.model, env.data, np.array([x, y, 2.0]), np.array([0.0, 0.0, -1.0]),
        None, True, -1, geom_id, normal,
    )
    assert distance >= 0
    return 2 - distance, env.model.geom(int(geom_id[0])).name, normal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    env = ResponsiveDriveEnv(scene="terrain", randomize_commands=False,
                             render_mode="rgb_array" if args.render else None)
    flat = ResponsiveDriveEnv(randomize_commands=False)
    try:
        env.reset(seed=42)
        flat.reset(seed=42)
        # 地形固定在世界上，小车的动力学参数与动作范围保持一致。
        np.testing.assert_array_equal(env.model.body_mass, flat.model.body_mass)
        np.testing.assert_array_equal(env.model.body_inertia, flat.model.body_inertia)
        np.testing.assert_array_equal(env.model.actuator_gear, flat.model.actuator_gear)
        for x, y, height, name in (
            (1.19, 0.5, 0, "floor"),
            (1.21, 0.5, 0.2, "terrain_step_1"),
            (1.69, 0.5, 0.2, "terrain_step_1"),
            (1.71, 0.5, 0.4, "terrain_step_2"),
            (2.5, 0.5, 0.4, "terrain_platform"),
        ):
            actual, hit, _ = surface(env, x, y)
            np.testing.assert_allclose(actual, height, atol=1e-6)
            assert hit == name, (hit, name)
        run = 0.4 / np.tan(np.deg2rad(17))
        for start, y, name, rise in ((2.2 - run, -0.5, "terrain_access_ramp", 0.4),
                                      (0.2, -1.7, "terrain_drop_ramp", 0.2)):
            ramp_run = rise / np.tan(np.deg2rad(17))
            for fraction in (0.1, 0.5, 0.9):
                height, hit, normal = surface(env, start + ramp_run * fraction, y)
                np.testing.assert_allclose(height, rise * fraction, atol=1e-6)
                angle = np.rad2deg(np.arccos(normal[2]))
                np.testing.assert_allclose(angle, 17, atol=1e-4)
                assert hit == name
        # 上台坡无缝接入高台；独立坡末端越过边缘后，下方直接是平地。
        np.testing.assert_allclose(surface(env, 2.20001, -0.5)[0], 0.4, atol=1e-6)
        np.testing.assert_allclose(surface(env, 0.2 + run / 2 + 0.001, -1.7)[0], 0, atol=1e-6)
        print("PASS: 400 mm platform, two 200 mm risers spaced 500 mm, 17-degree ramps; independent ramp height 200 mm")

        # 把轮胎放到坡面稍下方，确认坡面参与接触计算，而不只是可视模型。
        env.data.qpos[:3] = [2.2 - run / 2, -0.5, 0.2 + 0.03 / np.cos(np.deg2rad(17)) - 0.001]
        half_pitch = -np.deg2rad(17) / 2
        env.data.qpos[3:7] = [np.cos(half_pitch), 0, np.sin(half_pitch), 0]
        mujoco.mj_forward(env.model, env.data)
        pairs = [{env.model.geom(c.geom1).name, env.model.geom(c.geom2).name}
                 for c in env.data.contact]
        assert {"terrain_access_ramp", "left_tyre"} in pairs, pairs
        assert {"terrain_access_ramp", "right_tyre"} in pairs, pairs

        for test_env in (env, flat):
            test_env.reset(seed=42, options={"pitch": 0})
            test_env.data.qpos[:3] = [2.7, 0.5, 0.4302]
            test_env.data.qvel.fill(0)
            mujoco.mj_forward(test_env.model, test_env.data)
            _, _, ended, _, info = test_env.step(np.zeros(2))
            if test_env is env:
                assert not ended, info
            else:
                assert ended and info["termination_reason"] == "fallen", info
        print("PASS: wheel/ramp contacts; terrain elevation allowed; original flat height limit preserved")
        if args.render:
            from PIL import Image

            env.reset(seed=42)
            output = Path(__file__).resolve().parent / "runs/terrain_preview.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(env.render()).save(output)
            print(f"Preview: {output}")
    finally:
        env.close()
        flat.close()


if __name__ == "__main__":
    main()
