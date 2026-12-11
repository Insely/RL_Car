"""可配置速度范围的地形环境：上下坡、200 mm 飞坡、下两级台阶。

额外观测来自仿真接触与向下测距，真实小车需要相应的状态估计/测距传感器。
没有更改车轮尺寸、质量、摩擦或电机扭矩，也不修改仿真中的真实速度。
"""

import mujoco
import numpy as np
from gymnasium import spaces
from copy import deepcopy

from .responsive import ResponsiveDriveEnv


ROUTES = {
    "flat": (0.0, -3.0, 0.0302, 0.0, 0.0),
    "uphill": (0.40, -0.5, 0.0302, 0.0, 2.7),
    "downhill": (2.75, -0.5, 0.4302, np.pi, 0.4),
    "jump": (-0.30, -1.7, 0.0302, 0.0, 1.55),
    "stairs_down": (2.75, 0.5, 0.4302, np.pi, 0.65),
    "platform_hold": (3.15, -0.5, 0.4302, 0.0, 3.4),
    "step_hold": (1.44, 0.5, 0.2302, 0.0, 1.7),
    "slope_start": (1.4, -0.5, (1.4 - 0.891658952602) * np.tan(np.deg2rad(17))
                    + 0.03 / np.cos(np.deg2rad(17)) + 0.0002, 0.0, 2.7),
}

TRAIN_ROUTE_PROBABILITIES = [0.18, 0.15, 0.10, 0.14, 0.13, 0.10, 0.10, 0.10]

TERRAIN_WEIGHTS = {"alive": 6.0, "tilt": 6.0, "forward_error": 120.0,
                   "turn_error": 4.0, "lateral_velocity": 2.0, "pitch_rate": 0.03,
                   "action": 0.01, "action_change": 0.03, "stop_velocity": 2.0}

STOPPING_CONFIG = {"brake_rate": 12.0, "hold_speed": 0.03, "hold_time": 0.08,
                   "hold_gain": 1.5, "hold_max_speed": 0.15, "velocity_weight": 8.0,
                   "position_weight": 100.0, "fall_penalty": 50.0, "training_stop_probability": 0.6}


class TerrainDriveEnv(ResponsiveDriveEnv):
    command_limits = np.array([0.5, 0.8], dtype=np.float32)

    def __init__(self, *, route=None, config=None, scene="terrain", include_entry_feature=True,
                 frame_skip=5, command_limits=None, command_rates=None, stopping=None,
                 slope_forward_rate=None, **kwargs):
        if route is not None and route not in ROUTES:
            raise ValueError(f"Unknown route: {route}")
        self.fixed_route = route
        self.route = route or "flat"
        self.include_entry_feature = include_entry_feature
        self.command_limits = np.array(self.command_limits if command_limits is None else command_limits, dtype=np.float32)
        if self.command_limits.shape != (2,) or not np.isfinite(self.command_limits).all() or np.any(self.command_limits <= 0) or np.any(self.command_limits > 1.5):
            raise ValueError("command_limits must contain two positive limits <= 1.5")
        self.command_rates = None if command_rates is None else np.asarray(command_rates, dtype=np.float32)
        if self.command_rates is not None and (not include_entry_feature or self.command_rates.shape != (2,) or
                not np.isfinite(self.command_rates).all() or np.any(self.command_rates <= 0)):
            raise ValueError("command_rates requires entry features and two finite positive rates")
        self._filtered_command = np.zeros(2, dtype=np.float32)
        self.stopping = None
        if stopping is not None:
            if self.command_rates is None or set(stopping) - set(STOPPING_CONFIG):
                raise ValueError("Stopping settings require ramped commands and known keys")
            self.stopping = {**STOPPING_CONFIG, **deepcopy(stopping)}
            if not all(np.isfinite(v) and v > 0 for v in self.stopping.values()):
                raise ValueError("Stopping settings must be finite and positive")
        self._stop_anchor = None
        self._hold_elapsed = 0.0
        self._training_stop_pending = False
        self._training_restart_step = None
        if slope_forward_rate is not None and (not np.isfinite(slope_forward_rate) or slope_forward_rate <= 0):
            raise ValueError("slope_forward_rate must be finite and positive")
        self.slope_forward_rate = slope_forward_rate
        if frame_skip not in (1, 2, 5):
            raise ValueError("frame_skip must be 1, 2 or 5")
        explicit_episode_limit = "max_episode_steps" in kwargs
        settings = deepcopy(config) if config is not None else {}
        weights = dict(TERRAIN_WEIGHTS)
        weights.update(settings.get("weights", {}))
        settings["weights"] = weights
        super().__init__(config=settings, scene=scene, **kwargs)
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip
        self.metadata = {**self.metadata, "render_fps": round(1 / self.dt)}
        if not explicit_episode_limit:
            self.max_episode_steps = round(10 / self.dt)
        dimension = (25 if include_entry_feature else 24) + (2 if self.command_rates is not None else 0)
        dimension += 3 if self.stopping is not None else 0
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(dimension,), dtype=np.float32)
        # 测距只看世界中的地面/地形，不让车身或自己的轮胎遮挡射线。
        # 车体显示网格在组 1，隐藏的碰撞代理在组 3；两组均排除在测距之外。
        # 只迁移默认组，保留碰撞代理的可见性设置。
        robot_default_group = (self.model.geom_bodyid != 0) & (self.model.geom_group == 0)
        self.model.geom_group[robot_default_group] = 1
        self._ray_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self._tyres = [self.model.geom(name).id for name in ("left_tyre", "right_tyre")]
        self._terrain_cache = None

    def terrain_state(self):
        # 同一物理状态在 observation、info 中各读取一次；复用测距结果。
        # 加入位置和竖直速度，手动改状态或 reset 后也能正确失效。
        key = (float(self.data.time), self.data.qpos[:7].tobytes(), float(self.data.qvel[2]), self.data.ncon)
        if self._terrain_cache is not None and self._terrain_cache[0] == key:
            return self._terrain_cache[1], self._terrain_cache[2]
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        heading = rotation[:2, 0].copy()
        heading /= max(np.linalg.norm(heading), 1e-8)
        # 接触标志只统计轮胎与静态世界的接触。
        grounded = np.zeros(2)
        body_contact = False
        for contact in self.data.contact:
            g1, g2 = contact.geom1, contact.geom2
            if (self.model.geom_bodyid[g1] == 0) == (self.model.geom_bodyid[g2] == 0):
                continue
            robot_geom = g2 if self.model.geom_bodyid[g1] == 0 else g1
            if robot_geom in self._tyres:
                grounded[self._tyres.index(robot_geom)] = 1
            else:
                body_contact = True
        heights = []
        slope = 0.0
        for offset in (-0.12, 0.0, 0.12, 0.3, 0.6):
            point = self.data.qpos[:3].copy()
            point[:2] += heading * offset
            point[2] += 1.0
            normal = np.zeros(3)
            distance = mujoco.mj_ray(self.model, self.data, point, np.array([0., 0., -1.]),
                                     self._ray_groups, True, -1, None, normal)
            height = point[2] - distance if distance >= 0 else 0.0
            heights.append(self.data.qpos[2] - height - 0.03)
            if offset == 0.0:
                slope = float(np.arctan2(-normal[:2] @ heading, normal[2]))
        extra = np.array([self.data.qvel[2], *grounded, slope, *heights], dtype=np.float32)
        self._terrain_cache = (key, extra, body_contact)
        return extra, body_contact

    def _observation(self):
        base = super()._observation()
        if self.command_rates is not None:
            base[13:15] = self._filtered_command / self.command_limits
        extra, _ = self.terrain_state()
        # 0..14 与前版含义相同；15=竖直速度，16..17=两轮触地，18=坡度，
        # 19..23=后方/当前位置/前方三个位置的轮轴对地间距（减去轮半径）。
        observation = np.concatenate([base, extra])
        if self.include_entry_feature:
            # 将“轮子即将接触坡脚”的窄时间窗口显式提供给网络。
            # 只由当前/前方测距差得到，不读取未来状态或参考控制器输出。
            change = extra[5] - extra[6]
            entry = np.clip((change - 0.032) / 0.002, 0, 1) if abs(extra[3]) < 0.01 and change < 0.055 else 0
            observation = np.append(observation, np.float32(entry))
        if self.command_rates is not None:
            # 同时提供平滑后的参考和用户最终目标，变化率限制的状态对网络可见。
            observation = np.concatenate([observation, self.command / self.command_limits])
        if self.stopping is not None:
            observation = np.concatenate([observation, self._hold_state()])
        return observation.astype(np.float32)

    def _hold_state(self):
        if self._stop_anchor is None or np.any(np.abs(self.command) > 1e-6):
            return np.zeros(3, dtype=np.float32)
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        delta = np.append(self.data.qpos[:2] - self._stop_anchor, 0.0)
        error = rotation.T @ delta
        return np.array([error[0], error[1], 1.0], dtype=np.float32)

    def set_training_route(self, route):
        """示范阶段切换出生路线；仅在下一次 reset 时改变出生位置。"""
        if route is not None and route not in ROUTES:
            raise ValueError("Unknown training route")
        self.fixed_route = route

    def _info(self):
        info = super()._info()
        extra, contact = self.terrain_state()
        info.update({"grounded": bool(np.any(extra[1:3])), "body_contact": contact,
                     "vertical_velocity": float(extra[0]), "surface_slope": float(extra[3]),
                     "route": self.route})
        if self.command_rates is not None:
            info.update(filtered_target_forward=float(self._filtered_command[0]),
                        filtered_target_turn=float(self._filtered_command[1]))
        if self.stopping is not None:
            hold = self._hold_state()
            info.update(hold_active=bool(hold[2]), stop_position_error=float(np.linalg.norm(hold[:2])))
        return info

    def reset(self, *, seed=None, options=None):
        self._filtered_command.fill(0)
        self._stop_anchor = None
        self._hold_elapsed = 0.0
        self._training_stop_pending = False
        self._training_restart_step = None
        obs, info = super().reset(seed=seed, options=options)
        # 交互播放从原点出发；训练和自动验证可以指定路线出生点。
        route = (options or {}).get("route", self.fixed_route)
        if route is None and self.randomize_commands:
            route = str(self.np_random.choice(list(ROUTES), p=TRAIN_ROUTE_PROBABILITIES))
        if route is not None:
            self.route = route
            x, y, z, yaw, _ = ROUTES[route]
            if self.command_limits[0] > 0.5:
                x = {"flat": 0.0, "uphill": -0.4, "downhill": 3.2,
                     "jump": -0.9, "stairs_down": 3.2}.get(route, x)
            if route == "flat" and self.command_limits[0] > 0.5:
                # 高速组合转弯半径更大，平地测试远离课程地形，避免误撞独立坡。
                y = -5.0
            if self.randomize_commands:
                # 半坡出生点沿坡平移时同步调整高度，避免插入坡面。
                old_x = x
                x += self.np_random.uniform(-0.08, 0.08)
                y += self.np_random.uniform(-0.015, 0.015)
                yaw += self.np_random.uniform(-0.015, 0.015)
                if route == "slope_start":
                    z += (x - old_x) * np.tan(np.deg2rad(17))
            offset = (options or {}).get("spawn_offset", (0, 0, 0))
            if options and 'spawn_height' in options:
                z=float(options['spawn_height'])
                if not np.isfinite(z) or z<=0:
                    raise ValueError('spawn_height must be positive and finite')
            x += offset[0]
            y += offset[1]
            yaw += offset[2]
            if route == "slope_start":
                z += offset[0] * np.tan(np.deg2rad(17))
            pitch = info["pitch"]
            # 四元数顺序为 w,x,y,z：世界偏航 × 车身俯仰。
            cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
            cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
            self.data.qpos[:3] = [x, y, z]
            self.data.qpos[3:7] = [cy * cp, -sy * sp, cy * sp, sy * cp]
            self._episode_origin[:] = self.data.qpos[:2]
            mujoco.mj_forward(self.model, self.data)
            if not (options and "command" in options):
                maximum = float(self.command_limits[0])
                speed = self.np_random.uniform(0.7 * maximum, maximum) if self.randomize_commands else maximum
                if route in ("platform_hold", "step_hold", "slope_start"):
                    speed = 0.0
                self.set_command(speed, 0)
            self._manual_command = route != "flat" or not self.randomize_commands
            if route == "slope_start" and self.randomize_commands:
                self._training_restart_step = round(self.np_random.uniform(1.5, 3.0) / self.dt)
            if self.stopping is not None and self.randomize_commands and self.fixed_route is None and route in ("uphill", "downhill"):
                self._training_stop_pending = self.np_random.random() < self.stopping["training_stop_probability"]
        return self._observation(), self._info()

    def step(self, action):
        if self._training_restart_step is not None and self._steps >= self._training_restart_step:
            self.set_command(float(self.np_random.uniform(0.5, 1.0) * self.command_limits[0]), 0)
            self._training_restart_step = None
        if self._training_stop_pending:
            at_stop = self.data.qpos[0] >= 1.4 if self.route == "uphill" else self.data.qpos[0] <= 1.6
            if at_stop:
                self.set_command(0, 0)
                self._training_stop_pending = False
        if self.command_rates is not None:
            target = self.command.copy()
            rates = self.command_rates.copy()
            if self.slope_forward_rate is not None and abs(self.terrain_state()[0][3]) > 0.05:
                # 只限制参考速度的爬升；真实速度仍由轮子扭矩和接触动力学决定。
                rates[0] = min(rates[0], self.slope_forward_rate)
            if self.stopping is not None:
                current, requested = self._filtered_command[0], target[0]
                if current * requested < 0:
                    # 反向时先制动到零，再按正常加速率进入相反方向。
                    target[0] = 0
                    rates[0] = self.stopping["brake_rate"]
                elif abs(requested) < abs(current):
                    rates[0] = self.stopping["brake_rate"]
            delta = np.clip(target - self._filtered_command, -rates * self.dt, rates * self.dt)
            self._filtered_command += delta
        observation, reward, terminated, truncated, info = super().step(action)
        if self.stopping is not None:
            stopped_command = np.all(np.abs(self.command) < 1e-6)
            if not stopped_command:
                self._stop_anchor = None
                self._hold_elapsed = 0.0
            elif self._stop_anchor is None:
                speed = np.hypot(info["forward_velocity"], info["lateral_velocity"])
                ready = info["grounded"] and speed < self.stopping["hold_speed"] and abs(info["yaw_rate"]) < 0.08
                self._hold_elapsed = self._hold_elapsed + self.dt if ready else 0.0
                if self._hold_elapsed >= self.stopping["hold_time"]:
                    # 只记录目标位置；不修改 qpos/qvel，也不倒回按下空格时的位置。
                    self._stop_anchor = self.data.qpos[:2].copy()
            observation = self._observation()
            hold = self._hold_state()
            info.update(hold_active=bool(hold[2]), stop_position_error=float(np.linalg.norm(hold[:2])))
        return observation, reward, terminated, truncated, info

    def _termination_penalty(self, reason):
        if reason != "fallen":
            return super()._termination_penalty(reason)
        return self.stopping["fall_penalty"] if self.stopping is not None else 5.0

    def _sample_command(self):
        # 平地保留停止、正反向、转向和组合运动；地形路线先练固定速度通行。
        probabilities = [0.45, 0.25, 0.1, 0.2] if self.stopping is not None else [0.25, 0.4, 0.15, 0.2]
        mode = self.np_random.choice(4, p=probabilities)
        self.command.fill(0)
        if mode in (1, 3):
            self.command[0] = self.np_random.choice([-1, 1]) * self.np_random.uniform(0.3 * self.command_limits[0], self.command_limits[0])
        if mode in (2, 3):
            self.command[1] = self.np_random.choice([-1, 1]) * self.np_random.uniform(0.25 * self.command_limits[1], self.command_limits[1])
        low, high = self.config["command_interval"]
        self._next_command_step = self._steps + int(self.np_random.integers(low, high))

    def _reward(self, info, action, action_change):
        # 持续考核过渡中的速度误差，而不是只看最终恢复后的稳态。
        w = self.config["weights"]
        forward_error = info["forward_velocity"] - info.get("filtered_target_forward", info["target_forward"])
        turn_error = info["yaw_rate"] - info.get("filtered_target_turn", info["target_turn"])
        reward = (
            w["alive"] - w["forward_error"] * forward_error ** 2 - w["turn_error"] * turn_error ** 2
            - w["tilt"] * info["tilt"] ** 2 - w["pitch_rate"] * self.data.sensor("body_gyro").data[1] ** 2
            - w["lateral_velocity"] * info["lateral_velocity"] ** 2
            - w["action"] * np.square(action).sum() - w["action_change"] * np.square(action_change).sum()
            - 10 * info["body_contact"]  # 保留原来的碰撞处罚，轮胎正常接触不在此列。
        )
        if np.all(np.abs(self.command) < 1e-6):
            weight = self.stopping["velocity_weight"] if self.stopping is not None else w["stop_velocity"]
            reward -= weight * abs(info["forward_velocity"])
            if self.stopping is not None and info["hold_active"]:
                reward -= self.stopping["position_weight"] * info["stop_position_error"] ** 2
        return float(reward)
