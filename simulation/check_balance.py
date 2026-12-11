"""基础平衡环境的检查入口，不训练策略。

python check_balance.py：检查接口、初始状态和回合结束条件。
python check_balance.py --render：额外生成一张小车图片。
assert 表示“这个条件应该成立”；不成立时程序报错，提示检查失败。
"""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / ".matplotlib"))

import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from balance_bot import BalanceBotEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    env = BalanceBotEnv(render_mode="rgb_array" if args.render else None)
    try:
        # SB3 的检查工具会用少量动作试运行环境，检查返回格式、类型、维度等。
        check_env(env, warn=True, skip_render_check=True)
        # nq：位置状态的数目；nv：速度状态的数目；nu：执行器输入数目。
        # 自由车身位置用 XYZ + 四元数共 7 项，另加两个车轮关节得到 nq=9。
        # 车身速度用平移 3 项 + 角速度 3 项，另加两个轮速得到 nv=8。
        assert (env.model.nq, env.model.nv, env.model.nu) == (9, 8, 2)
        first, _ = env.reset(seed=123)
        second, _ = env.reset(seed=123)
        np.testing.assert_array_equal(first, second)  # 相同种子的初始观测应完全相同。
        assert env.model.geom("left_tyre").size[0] == 0.03
        assert env.model.geom("right_tyre").size[0] == 0.03
        print(f"PASS: Gymnasium/SB3 API, deterministic reset; mass={mujoco.mj_getTotalmass(env.model):.3f} kg")

        # 从略微倾斜的状态开始，两轮始终给零输入，确认小车会自然倒下。
        env.reset(seed=123, options={"pitch": 0.04})
        for _ in range(1000):
            # _ 表示这个返回值在此处不使用；这里只关心是否结束和结束原因。
            _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            if terminated or truncated:
                break
        assert terminated and info["termination_reason"] == "fallen", info
        print(f"PASS: an uncontrolled tilted robot falls after {info['elapsed_seconds']:.2f}s")

        env.reset(seed=123)
        # 这是测试专用的状态设置：把车放到离起点 1.1 米处，检查越界判定。
        env.data.qpos[0] = 1.1
        mujoco.mj_forward(env.model, env.data)
        _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        assert terminated and not truncated and info["termination_reason"] == "out_of_bounds"
        print("PASS: leaving the balance area ends the episode")
        if args.render:
            env.reset(seed=123)
            frame = env.render()
            # 图片数组为“高 × 宽 × RGB 三通道”，每个通道用 0～255 整数表示。
            assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
            assert frame.max() > frame.min()
            from PIL import Image

            output = ROOT / "runs" / "balance_preview.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(output)
            print(f"PASS: rendering; preview saved to {output}")
    finally:
        env.close()
    # 单独创建只允许执行一步的环境，确认“时间到”和“倒下”是两种结束。
    short = BalanceBotEnv(max_episode_steps=1)
    try:
        short.reset(seed=123, options={"pitch": 0})
        _, _, terminated, truncated, _ = short.step(np.zeros(2, dtype=np.float32))
        assert truncated and not terminated
        print("PASS: time limits truncate instead of terminating")
    finally:
        short.close()


# 直接运行本文件才检查，被导入时不自动执行。
if __name__ == "__main__":
    main()
