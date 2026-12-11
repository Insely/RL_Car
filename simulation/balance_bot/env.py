"""两轮小车的基础平衡环境：让小车尽量直立，并留在起点附近。

这个文件负责“仿真世界”，不负责训练神经网络。
训练程序反复调用：reset() 开始一回合 → step(action) 执行动作 → 获取反馈。
render() 用于看画面，close() 用于释放窗口和渲染资源。

坐标约定：X 向前、Y 向左、Z 向上；长度用米，角度用弧度。
文件中以下划线开头的方法和变量，如 _reward、_steps，约定为内部使用。
"""

from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


# __file__ 是当前 Python 文件的路径，parent 是它所在的目录。
# 用它定位 XML，即使从其他目录启动程序，也能找到小车模型。
MODEL_PATH = Path(__file__).parent / "assets" / "balance_bot.xml"


class BalanceBotEnv(gym.Env):
    """继承 Gymnasium 的环境接口，供 PPO 等算法统一调用。"""

    # human：弹出窗口；rgb_array：返回一张图片；None：只计算物理，不显示。
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 100}

    def __init__(self, render_mode=None, max_episode_steps=1000, key_callback=None, scene="flat", model_path=None):
        """创建环境；默认每回合最多 1000 个控制步，即 10 秒仿真时间。"""
        super().__init__()
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if scene not in ("flat", "terrain"):
            raise ValueError("scene must be flat or terrain")
        self.scene = scene
        self.render_mode = render_mode
        # model 保存固定配置：几何、质量、关节、电机、物理步长等。
        # data 保存运行状态：位置、速度、控制输入、接触信息等。
        model_path = Path(model_path) if model_path is not None else (MODEL_PATH if scene == "flat" else MODEL_PATH.with_name("balance_bot_terrain.xml"))
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        # 一个控制步内保持同一个动作，连续计算 5 个物理步。
        # XML 中物理步长为 0.002 秒，因此策略每 0.01 秒做一次决策。
        self.frame_skip = 5
        self.dt = self.model.opt.timestep * self.frame_skip
        self.max_episode_steps = max_episode_steps
        self.distance_limit = 1.0
        self.fall_tilt_deg = 35.0
        self.key_callback = key_callback
        # Box 表示连续数值空间；shape=(2,) 表示两个数：[左轮指令, 右轮指令]。
        # 每个数限制在 [-1, 1]，XML 中的电机 gear 将其换算为扭矩。
        # float32 是神经网络常用的 32 位浮点数格式。
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # 观测是提供给策略的 17 个状态数值；这里不人为限定数值上下界。
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float32)
        self.chassis_id = self.model.body("chassis").id
        # dofadr 是关节在速度数组 qvel 中的起始索引。
        # 按关节名字查索引，避免把位置数组 qpos 和速度数组 qvel 的索引混用。
        self.wheel_dofs = [
            self.model.joint(name).dofadr[0] for name in ("left_axle", "right_axle")
        ]
        self._last_action = np.zeros(2, dtype=np.float32)  # 记录上一步的两个轮指令。
        self._episode_origin = np.zeros(2)  # 活动半径相对本回合出生点计算。
        self._steps = 0
        self._viewer = None
        self._renderer = None
        # 相机只影响观看角度，不参与物理仿真或控制。
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self._camera.trackbodyid = self.chassis_id
        self._camera.distance = 0.65
        self._camera.azimuth = 135
        self._camera.elevation = -18
        if scene == "terrain":
            # 默认从全景开始，方便同时看到三条路线；鼠标仍由原生窗口处理。
            self.model.geom_size[self.model.geom("floor").id, :2] = 6
            self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._camera.lookat[:] = [1.6, -0.55, 0.15]
            self._camera.distance = 5.2
            self._camera.azimuth = 145
            self._camera.elevation = -40

    def _observation(self):
        """把当前物理状态拼成策略输入；np.concatenate 表示按顺序连接数组。"""
        # xmat 是展平的旋转矩阵，reshape 将 9 个数恢复成 3×3 矩阵。
        # 该矩阵用于在车身坐标和世界坐标之间转换方向。
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        # 不输入车轮累计转角：圆形轮胎转过多少整圈，对当前接触形状没有区别。
        # 以下注释中的 [起:止] 是 Python 切片，包含起点、不包含终点。
        return np.concatenate([
            # 观测 [0:2]：车身世界坐标 X、Y；[2:5]：世界竖直在车身坐标中的方向。
            # 观测 [5:7]：车头前向在世界 XY 平面上的两个分量。
            self.data.qpos[:2], rotation[2, :], rotation[:2, 0],
            # [7:10]：IMU 所在位置的速度，以车身坐标表示，单位 m/s。
            self.data.sensor("body_velocity").data,
            # [10:13]：IMU 测得的三轴角速度，单位 rad/s。
            self.data.sensor("body_gyro").data,
            # [13:15]：两轮相对车身的角速度 × 0.03 m 轮半径。
            # 得到轮缘相对运动速度的量级，不等同于地面上实测车速。
            self.data.qvel[self.wheel_dofs] * 0.03,
            # [15:17]：上一次动作，让策略知道前一步用了多大的控制量。
            self._last_action,
        ]).astype(np.float32)

    def _info(self):
        """整理用于日志和判断回合结束的信息；info 字典本身不直接输入策略。"""
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        return {
            # pitch：前后俯仰；roll：左右侧倾；tilt：车身竖轴偏离世界竖直的夹角。
            "pitch": float(np.arctan2(-rotation[2, 0], rotation[2, 2])),
            "roll": float(np.arctan2(rotation[2, 1], rotation[2, 2])),
            # clip 防止浮点误差让 arccos 的输入超出合法范围 [-1, 1]。
            "tilt": float(np.arccos(np.clip(rotation[2, 2], -1, 1))),
            "distance": float(np.linalg.norm(self.data.qpos[:2] - self._episode_origin)),
            "elapsed_seconds": self._steps * self.dt,
        }

    def reset(self, *, seed=None, options=None):
        """开始新回合，返回 (初始观测, 附加信息)。

        seed 控制随机数，使用相同 seed 可重复同样的初始状态。
        options 可指定初始俯仰，例如 options={"pitch": 0.04}。
        参数中的 * 表示后面的参数必须写名字传入，如 reset(seed=42)。
        """
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._episode_origin[:] = self.data.qpos[:2]
        # 绕轮轴方向稍微倾斜，让两轮仍在同一高度。
        # uniform 在给定区间内随机取值；0.05 rad 约等于 2.86°。
        pitch = float((options or {}).get("pitch", self.np_random.uniform(-0.05, 0.05)))
        if not np.isfinite(pitch) or abs(pitch) >= np.deg2rad(self.fall_tilt_deg):
            raise ValueError(f"Initial pitch must be finite and inside +/-{self.fall_tilt_deg:g} degrees")
        # 自由关节 qpos 的前 3 项是 XYZ，随后 4 项是四元数 [w, x, y, z]。
        # 四元数用来描述三维姿态；这里表示绕 Y 轴转动 pitch。
        self.data.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
        # qvel 前 3 项是平移速度，随后 3 项是角速度；索引 4 对应俯仰角速度。
        self.data.qvel[4] = self.np_random.uniform(-0.03, 0.03)
        self._steps = 0
        self._last_action.fill(0)
        # 根据刚设置的位置和速度更新派生量、传感器等，不推进仿真时间。
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._info()

    def step(self, action):
        """执行一次控制，返回 (新观测, 奖励, 任务终止, 时间截断, 附加信息)。"""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Action must contain two finite motor commands")
        action = np.clip(action, -1, 1)  # 超出动作范围的数值截到边界。
        action_change = action - self._last_action
        # data.ctrl 是 MuJoCo 的执行器输入；mj_step 才真正推进物理运动。
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        # 用最后一个物理步完成后的状态重新计算观测所需的量。
        mujoco.mj_forward(self.model, self.data)
        self._steps += 1
        self._last_action[:] = action
        observation = self._observation()
        # NaN 表示无效数值，inf 表示无穷大；异常状态不继续作为正常回合处理。
        finite = bool(np.isfinite(observation).all())
        if not finite:
            return np.nan_to_num(observation), -5.0, True, False, {
                "failure": "nonfinite_state", "termination_reason": "nonfinite_state",
                "is_success": False, "route": getattr(self, "route", "flat"),
            }
        info = self._info()
        # 倾斜超过 35°或轮轴高度异常视为倒下，距离超限视为越界。
        # 平地保留原高度上限；地形中允许爬升和短暂腾空，不能用绝对高度判倒。
        fell = self._has_fallen(info)
        out_of_bounds = info["distance"] > self.distance_limit
        # terminated 是任务条件导致结束；truncated 是达到时间上限。
        # 两者需要区分，强化学习算法处理回报估计时会用到这个区别。
        terminated = bool(fell or out_of_bounds)
        truncated = bool(self._steps >= self.max_episode_steps and not terminated)
        # self._reward 也可能调用子类 DriveBotEnv 重写的奖励函数。
        reward = self._reward(info, action, action_change)
        reason = "fallen" if fell else "out_of_bounds" if out_of_bounds else "time_limit" if truncated else None
        if terminated:
            reward -= self._termination_penalty(reason)
        # 当前“成功”只表示坚持到时间上限，不代表速度跟踪或位置控制精确。
        info["is_success"] = truncated
        info["termination_reason"] = reason
        return observation, float(reward), terminated, truncated, info

    def _has_fallen(self, info):
        """基础环境保留原判定；地形子类可区分碰撞与真正的姿态失稳。"""
        invalid_height = self.data.qpos[2] <= 0.015 or (
            self.scene == "flat" and self.data.qpos[2] >= 0.08
        )
        return info["tilt"] > np.deg2rad(self.fall_tilt_deg) or invalid_height

    def _termination_penalty(self, reason):
        return 5.0

    def _reward(self, info, action, action_change):
        """基础评分：鼓励直立，并扣除位置偏移、速度和控制量的分数。

        PPO 会尝试提高一段时间内的累计奖励，而不只是当前这一步的分数。
        这里是初始设定；各项前面的数字是权重，不是物理定律。
        """
        speed_squared = float(np.square(self.data.qvel[:2]).sum())
        return (
            np.exp(-5.0 * info["tilt"] ** 2)  # 越直立越接近 1，倾斜后逐渐减小。
            - 0.3 * info["distance"] ** 2  # 离起点越远，扣分越多。
            - 0.05 * speed_squared  # 惩罚平面移动速度过大。
            - 0.02 * self.data.sensor("body_gyro").data[2] ** 2  # 惩罚绕车身 Z 轴转动。
            - 0.005 * float(np.square(action).sum())  # 惩罚较大的电机指令。
            - 0.002 * float(np.square(action_change).sum())  # 惩罚动作变化过大。
        )

    def render(self):
        """按创建环境时选择的模式显示画面；此函数不会训练或预测动作。"""
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                # 第一次需要图片时才创建渲染器，后续复用。
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera=self._camera)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer

                # 使用原生被动查看器，macOS 用 mjpython 启动。
                # key_callback 只有按键编号，不能据此判断松开事件。
                self._viewer = mj_viewer.launch_passive(
                    self.model, self.data, key_callback=self.key_callback
                )
                # with 在操作结束后自动释放锁，避免与窗口线程同时修改相机。
                with self._viewer.lock():
                    self._viewer.cam.type = self._camera.type
                    self._viewer.cam.trackbodyid = self.chassis_id
                    self._viewer.cam.distance = self._camera.distance
                    self._viewer.cam.azimuth = self._camera.azimuth
                    self._viewer.cam.elevation = self._camera.elevation
                    self._viewer.cam.lookat[:] = self._camera.lookat
            self._viewer.sync()
        return None

    @property
    def viewer_running(self):
        """@property 让外部能用 env.viewer_running 读取窗口是否还在运行。"""
        return self._viewer is None or self._viewer.is_running()

    def close(self):
        """关闭窗口和渲染器；训练不需要窗口时，这里也可以安全调用。"""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
