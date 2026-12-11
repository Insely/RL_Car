"""响应速度实验环境：保留原来的 DriveBotEnv，单独迭代新策略。

没有 PID 或额外的平衡控制器；轮子扭矩仍由 PPO 神经网络输出。
配置随策略一起保存，避免用新环境参数错误播放旧策略。
"""

from copy import deepcopy

from gymnasium import spaces
import numpy as np

from .drive import DriveBotEnv


DEFAULT_CONFIG = {
    "torque_limit": 0.12,
    "action_alpha": 0.5,
    "command_interval": [150, 301],
    "weights": {
        "alive": 6.0,
        "tilt": 6.0,
        "forward_error": 80.0,
        "turn_error": 4.0,
        "lateral_velocity": 0.2,
        "pitch_rate": 0.01,
        "action": 0.05,
        "action_change": 0.1,
        "stop_velocity": 2.0,
    },
}


class ResponsiveDriveEnv(DriveBotEnv):
    def __init__(self, *, config=None, **kwargs):
        self.config = deepcopy(DEFAULT_CONFIG)
        if config is not None:
            unknown = set(config) - set(self.config)
            if unknown:
                raise ValueError(f"Unknown environment settings: {unknown}")
            for key, value in config.items():
                if key == "weights":
                    if set(value) - set(self.config["weights"]):
                        raise ValueError("Unknown reward weight")
                    self.config[key].update(value)
                else:
                    self.config[key] = value
        if not 0 < self.config["torque_limit"] <= 0.12:
            raise ValueError("torque_limit must be in (0, 0.12]")
        if not 0 < self.config["action_alpha"] <= 1:
            raise ValueError("action_alpha must be in (0, 1]")
        super().__init__(**kwargs)
        # 扭矩上限只是本实验策略的控制范围；XML 及旧环境不变。
        self.model.actuator_gear[:, 0] = self.config["torque_limit"]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)

    def _observation(self):
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        # 全部使用车身相关状态，去掉世界 XY 位置和绝对朝向。
        # 因而“前进”不依赖小车当前位于哪里、朝向世界的哪个方向。
        return np.concatenate([
            rotation[2, :],                       # 竖直方向，3 项。
            rotation.T @ self.data.qvel[:3],      # 轮轴处的车身坐标速度，3 项。
            self.data.sensor("body_gyro").data,    # 三轴角速度，3 项。
            self.data.qvel[self.wheel_dofs] * 0.03,  # 两轮轮缘速度，2 项。
            self._last_action,                    # 已施加的上一步动作，2 项。
            self.command / self.command_limits,  # 前后、转向目标，2 项。
        ]).astype(np.float32)

    def _sample_command(self):
        mode = self.np_random.choice(4, p=[0.4, 0.35, 0.15, 0.1])
        self.command.fill(0)
        # 一半使用离散目标，覆盖键盘最常用的速度；另一半使用连续目标。
        if mode in (1, 3):
            magnitude = (
                self.np_random.choice([0.05, 0.1, 0.15, 0.25])
                if self.np_random.random() < 0.5 else self.np_random.uniform(0.025, 0.25)
            )
            self.command[0] = magnitude * self.np_random.choice([-1, 1])
        if mode in (2, 3):
            magnitude = (
                self.np_random.choice([0.25, 0.5, 0.75, 1.0])
                if self.np_random.random() < 0.5 else self.np_random.uniform(0.1, 1.0)
            )
            self.command[1] = magnitude * self.np_random.choice([-1, 1])
        low, high = self.config["command_interval"]
        self._next_command_step = self._steps + int(self.np_random.integers(low, high))

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Action must contain two finite motor commands")
        # 一阶滤波抑制两个极限扭矩之间的逐帧切换；其状态已包含在观测中。
        alpha = self.config["action_alpha"]
        applied = alpha * np.clip(action, -1, 1) + (1 - alpha) * self._last_action
        return super().step(applied)

    def _reward(self, info, action, action_change):
        w = self.config["weights"]
        stop = abs(info["target_forward"]) < 1e-6 and abs(info["target_turn"]) < 1e-6
        # 平方误差在偏离目标较远时仍持续扣分，避免指数奖励过早接近零。
        return float(
            w["alive"]
            - w["tilt"] * info["tilt"] ** 2
            - w["forward_error"] * info["forward_error"] ** 2
            - w["turn_error"] * info["turn_error"] ** 2
            - w["lateral_velocity"] * info["lateral_velocity"] ** 2
            - w["pitch_rate"] * self.data.sensor("body_gyro").data[1] ** 2
            - w["action"] * np.square(action).sum()
            - w["action_change"] * np.square(action_change).sum()
            - w["stop_velocity"] * abs(info["forward_velocity"]) * stop
        )
