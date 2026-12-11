"""IMU+轮速历史观测分支。真值只用于奖励、评估和离线示范，不进入 actor 输入。"""

from collections import deque
from copy import deepcopy
from operator import index

import mujoco
import numpy as np
from gymnasium import spaces

from .deployment_state import DeploymentState
from .robustness import perturb_physics
from .terrain_drive import TerrainDriveEnv


TRAINING_UNCERTAINTY = {
    "mass_range": [0.9, 1.1], "com_mm": [1, 1, 3], "gain_range": [0.85, 1.15],
    "friction_range": [0.65, 1.15], "action_delay_steps": 3, "sensor_delay_steps": 2,
    "motor_tau_s": 0.006, "gravity_noise": 0.00175, "gyro_noise": 0.005, "wheel_noise": 0.0015,
}


# Signed 16-bit sensitivities from the original project's BMI088 driver at
# its configured ±3 g and ±2000 degree/s ranges.
BMI088_ACCEL_LSB = .0008974358974
BMI088_GYRO_LSB = .0010652644360316953


def quantize_imu(values, lsb):
    return np.clip(np.rint(values / lsb), -32768, 32767) * lsb


class ProprioDriveEnv(TerrainDriveEnv):
    def __init__(self, *, controller=None, randomization=None, randomize_dynamics=False,
                 config=None, scene="flat", route="flat", frame_skip=1, uncertainty=None,
                 reward_speed_frame="rolling", bmi088_adc=False, **kwargs):
        if frame_skip != 1:
            raise ValueError("The deployment branch currently uses 500 Hz only")
        if reward_speed_frame not in ("rolling", "body"):
            raise ValueError("Unknown reward velocity frame")
        self.reward_speed_frame = reward_speed_frame
        self.bmi088_adc = bool(bmi088_adc)
        settings = deepcopy(config) if config is not None else {}
        settings["action_alpha"] = 1.0  # 输出滤波在独立 DeploymentState 中完成。
        super().__init__(config=settings, scene=scene, route=route, frame_skip=1,
                         include_entry_feature=False, command_rates=None, stopping=None,
                         command_limits=[1.0, 1.5], **kwargs)
        self.controller_config = deepcopy(controller or {})
        self.controller = DeploymentState(dt=self.dt, **self.controller_config)
        self.observation_space = spaces.Box(-np.inf, np.inf,
                                            shape=(self.controller.frame_size * self.controller.history,), dtype=np.float32)
        self.randomization = deepcopy(randomization or TRAINING_UNCERTAINTY)
        self.randomize_dynamics = randomize_dynamics
        self.fixed_uncertainty = deepcopy(uncertainty or {})
        self.domain_rng = np.random.default_rng(0)
        self.nominal = {key: getattr(self.model, key).copy() for key in
                        ("body_mass", "body_inertia", "body_ipos", "actuator_gear", "geom_friction")}
        mujoco.mj_forward(self.model, self.data)
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        com = rotation.T @ (self.data.subtree_com[self.chassis_id] - self.data.xpos[self.chassis_id])
        self.nominal_trim = float(-np.arctan2(com[0], com[2]))
        self.parameters = {}
        self._ready = False
        self._truth_hold_anchor = None

    def reset(self, *, seed=None, options=None):
        self._ready = False
        self._truth_hold_anchor = None
        self.controller.reset()
        self.teacher_gain_cache = {}  # 每回合物理参数可能变化，离线线性化不能跨参数复用。
        if seed is not None:
            self.domain_rng = np.random.default_rng(seed + 9017)
        self.active_uncertainty = deepcopy((options or {}).get("uncertainty", self.randomization if self.randomize_dynamics else self.fixed_uncertainty))
        p = self.active_uncertainty
        if self.randomize_dynamics and not (options and "uncertainty" in options):
            p["action_delay_steps"] = int(self.domain_rng.integers(p.get("action_delay_steps", 0) + 1))
            p["sensor_delay_steps"] = int(self.domain_rng.integers(p.get("sensor_delay_steps", 0) + 1))
            p["motor_tau_s"] = float(self.domain_rng.uniform(0, p.get("motor_tau_s", 0)))
        self.parameters = perturb_physics(self, self.nominal, self.domain_rng, p)
        super().reset(seed=seed, options=options)
        self.action_queue = deque(np.zeros(2) for _ in range(p.get("action_delay_steps", 0)))
        common = index(p.get("sensor_delay_steps", 0))
        encoder_extra = index(p.get("encoder_extra_delay_steps", 0))
        accel_extra = index(p.get("accel_extra_delay_steps", 0))
        if min(common, encoder_extra, accel_extra) < 0:
            raise ValueError("Sensor delays must be nonnegative")
        self.sensor_delays = (common, common + encoder_extra, common + accel_extra)
        self.sensor_queue = None
        self.motor_state = np.zeros(2)
        self.sensor_time = None
        self.controller_time = None
        self.sensor_sample = None
        self._ready = True
        return self._observation(), self._info()

    def _sensors(self):
        if self.sensor_time != self.data.time:
            gravity = self.data.xmat[self.chassis_id].reshape(3, 3)[2, :].copy()
            gyro = self.data.sensor("body_gyro").data.copy()
            wheel = self.data.qvel[self.wheel_dofs].copy()
            sample = np.concatenate([gravity, gyro, wheel])
            if self.controller.include_accelerometer:
                sample = np.concatenate([sample, self.data.sensor("body_acceleration").data.copy()])
            common_delay, wheel_delay, accel_delay = self.sensor_delays
            if self.sensor_queue is None:
                self.sensor_queue = deque(sample.copy() for _ in range(max(self.sensor_delays) + 1))
            self.sensor_queue.append(sample)
            self.sensor_queue.popleft()
            sample = self.sensor_queue[-1-common_delay].copy()
            if wheel_delay != common_delay:
                sample[6:8] = self.sensor_queue[-1-wheel_delay][6:8]
            if self.controller.include_accelerometer and accel_delay != common_delay:
                sample[8:11] = self.sensor_queue[-1-accel_delay][8:11]
            p = self.active_uncertainty
            sample[:3] += self.domain_rng.normal(0, p.get("gravity_noise", 0), 3)
            sample[:3] /= max(np.linalg.norm(sample[:3]), 1e-9)
            sample[3:6] += self.domain_rng.normal(0, p.get("gyro_noise", 0), 3)
            sample[6:8] += self.domain_rng.normal(0, p.get("wheel_noise", 0) / self.controller.radius, 2)
            if self.controller.include_accelerometer:
                sample[8:11] += self.domain_rng.normal(0, p.get("accel_noise_m_s2", 0), 3)
            if self.bmi088_adc:
                sample[3:6] = quantize_imu(sample[3:6], BMI088_GYRO_LSB)
                if self.controller.include_accelerometer:
                    sample[8:11] = quantize_imu(sample[8:11], BMI088_ACCEL_LSB)
            # C620 转速报文以整数 RPM 表示；接口统一换算成机械 rad/s。
            sample[6:8] = np.round(sample[6:8] * 60 / (2 * np.pi)) * (2 * np.pi / 60)
            self.sensor_sample = sample
            self.sensor_time = float(self.data.time)
        return self.sensor_sample

    def _observation(self):
        if not self._ready:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        sample = self._sensors()
        self.controller.set_command(self.command)
        advance = self.controller_time is not None and self.controller_time != self.data.time
        result = self.controller.update(sample[:3], sample[3:6], sample[6:8], advance=advance,
                                        acceleration=sample[8:11] if self.controller.include_accelerometer else None)
        self.controller_time = float(self.data.time)
        return result

    def step(self, action):
        command = self.controller.motor_command(action)
        return self._step_sent_command(command)

    def _step_sent_command(self, command):
        """仿真执行接口；供完整 C 适配器闭环对照时传入其已经过滤的发送命令。"""
        self.action_queue.append(command)
        delayed = self.action_queue.popleft()
        tau = self.active_uncertainty.get("motor_tau_s", 0)
        alpha = 1 if tau == 0 else -np.expm1(-self.dt / tau)
        self.motor_state += alpha * (delayed - self.motor_state)
        start = self.active_uncertainty.get("push_start_s", 3)
        self.data.xfrc_applied[self.chassis_id] = 0
        if start <= self.data.time < start + self.active_uncertainty.get("push_duration_s", 0):
            heading = self.data.xmat[self.chassis_id].reshape(3, 3)[:, 0]
            self.data.xfrc_applied[self.chassis_id, :3] = heading * self.active_uncertainty.get("push_n", 0)
        return super().step(self.motor_state)

    def _info(self):
        info = super()._info()
        info.update(filtered_target_forward=float(self.controller.filtered[0]),
                    filtered_target_turn=float(self.controller.filtered[1]),
                    estimated_forward_velocity=self.controller.speed,
                    odometry_position_error=float(self.controller.odometry - self.controller.hold_anchor)
                    if self.controller.hold_anchor is not None else 0.0,
                    hold_active=self.controller.hold_anchor is not None)
        return info

    def _reward(self, info, action, action_change):
        # 真实速度和地形只参与训练评分，actor 的输入由独立传感器适配器生成。
        c = self.controller
        speed = self.controller.radius * (self.data.qvel[self.wheel_dofs].mean()
                                          + self.data.sensor("body_gyro").data[1])
        if self.reward_speed_frame == "body":
            speed = info["forward_velocity"]
        target = c.filtered[0]
        if c.hold_anchor is not None:
            target += np.clip(-1.5 * (c.odometry - c.hold_anchor), -0.15, 0.15)
        reward = (6 - 80 * (speed - target) ** 2 - 4 * (info["yaw_rate"] - c.filtered[1]) ** 2
                  - 6 * info["tilt"] ** 2 - 0.03 * self.data.sensor("body_gyro").data[1] ** 2
                  - 2 * info["lateral_velocity"] ** 2 - 0.01 * np.square(action).sum()
                  - 0.03 * np.square(action_change).sum() - 10 * info["body_contact"])
        if np.all(abs(c.requested) < 1e-6):
            reward -= 8 * abs(info["forward_velocity"])
            if c.hold_anchor is not None:
                if self._truth_hold_anchor is None:
                    self._truth_hold_anchor = self.data.qpos[:2].copy()
                reward -= 100 * np.linalg.norm(self.data.qpos[:2] - self._truth_hold_anchor)
        else:
            self._truth_hold_anchor = None
        return float(reward)

    def reference_action(self, reference=None):
        from .proprio_teacher import expert_action

        if reference is not None:
            self._offline_reference = reference
        return expert_action(self, self._offline_reference)
