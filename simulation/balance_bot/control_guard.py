"""受控台架阶段的输入新鲜度、姿态、推理结果检查及显式标定电流映射。

本模块不连接总线，不驱动实物。故障锁存后需显式重新解除；零电流不保证平衡车直立。
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BenchLimits:
    forward_command: float = .25
    turn_command: float = .8
    max_tilt_deg: float = 30.0
    sensor_timeout_s: float = .006
    command_timeout_s: float = .2
    loop_timeout_s: float = .006


class ControlGuard:
    def __init__(self, limits=None):
        self.limits = limits or BenchLimits()
        self.armed = False
        self.fault = "disarmed"
        self.last_tick = None

    def arm(self, *, calibration_verified, sensor_contract_verified):
        if not calibration_verified or not sensor_contract_verified:
            raise ValueError("Measured calibration and sensor contract must be verified before arming")
        self.armed, self.fault, self.last_tick = True, None, None

    def trip(self, reason):
        self.armed, self.fault = False, reason
        return False

    def check(self, *, now, imu_time, encoder_time, command_time, gravity, gyro, wheel_rad_s):
        if not self.armed:
            return False
        times = np.array([now, imu_time, encoder_time, command_time], dtype=float)
        values = [np.asarray(value, dtype=float) for value in (gravity, gyro, wheel_rad_s)]
        if any(value.shape != shape for value, shape in zip(values, ((3,), (3,), (2,)))):
            return self.trip("invalid_sensor_shape")
        if not np.isfinite(times).all() or not all(np.isfinite(value).all() for value in values):
            return self.trip("nonfinite_input")
        if any(time > now for time in (imu_time, encoder_time, command_time)):
            return self.trip("future_timestamp")
        if now - imu_time > self.limits.sensor_timeout_s or now - encoder_time > self.limits.sensor_timeout_s:
            return self.trip("stale_sensor")
        if now - command_time > self.limits.command_timeout_s:
            return self.trip("lost_command_heartbeat")
        if self.last_tick is not None and (now <= self.last_tick or now - self.last_tick > self.limits.loop_timeout_s):
            return self.trip("control_timing")
        norm = float(np.linalg.norm(values[0]))
        if norm < .5 or norm > 1.5:
            return self.trip("invalid_gravity")
        if values[0][2] / norm < np.cos(np.deg2rad(self.limits.max_tilt_deg)):
            return self.trip("tilt_limit")
        self.last_tick = float(now)
        return True

    def command(self, requested):
        requested = np.asarray(requested, dtype=float)
        if requested.shape != (2,) or not np.isfinite(requested).all():
            self.trip("invalid_command")
            return np.zeros(2)
        if not self.armed:
            return np.zeros(2)
        return np.clip(requested, [-self.limits.forward_command, -self.limits.turn_command],
                       [self.limits.forward_command, self.limits.turn_command])

    def action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            self.trip("invalid_inference")
        return np.clip(action, -1, 1) if self.armed else np.zeros(2)


class CalibratedC620Mapper:
    def __init__(self, *, torque_constant_nm_per_a, current_limit_a, motor_signs,
                 calibration_verified, torque_scale_nm=.12):
        kt = np.asarray(torque_constant_nm_per_a, dtype=float)
        limits = np.asarray(current_limit_a, dtype=float)
        signs = np.asarray(motor_signs, dtype=float)
        if (not calibration_verified or kt.shape != (2,) or limits.shape != (2,) or signs.shape != (2,)
                or not np.isfinite(kt).all() or not np.isfinite(limits).all()
                or np.any(kt <= 0) or np.any(limits <= 0) or np.any(limits > 20)
                or not np.all(np.isin(signs, [-1, 1])) or not np.isfinite(torque_scale_nm) or torque_scale_nm <= 0):
            raise ValueError("Explicit verified per-wheel torque/current calibration and signs are required")
        self.kt, self.limits, self.signs, self.torque_scale = kt, limits, signs, float(torque_scale_nm)

    def encode(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Invalid action")
        current = np.clip(np.clip(action, -1, 1) * self.torque_scale / self.kt, -self.limits, self.limits) * self.signs
        return np.clip(np.rint(current * (16384 / 20)), -16384, 16384).astype(np.int16)
