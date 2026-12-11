"""可复现的仿真不确定性注入；范围是压力测试假设，不代表实测参数。"""

from collections import deque

import mujoco
import numpy as np


PROFILES = {
    "nominal": {},
    "mass_com": {"mass_range": [0.85, 1.15], "com_mm": [2, 2, 5]},
    "motor_gain": {"gain_range": [0.8, 1.2]},
    "friction": {"friction_range": [0.5, 1.2]},
    "latency": {"action_delay_steps": 3, "sensor_delay_steps": 2, "motor_tau_s": 0.006},
    "noise": {"gravity_noise": 0.0035, "gyro_noise": 0.01, "wheel_noise": 0.003},
    "push": {"push_n": 1.0, "push_start_s": 3.0, "push_duration_s": 0.1},
    "combined": {"mass_range": [0.9, 1.1], "com_mm": [1, 1, 3], "gain_range": [0.9, 1.1],
                 "friction_range": [0.65, 1.15], "action_delay_steps": 2, "sensor_delay_steps": 1,
                 "motor_tau_s": 0.004, "gravity_noise": 0.00175, "gyro_noise": 0.005,
                 "wheel_noise": 0.0015, "push_n": 0.5, "push_start_s": 3.0, "push_duration_s": 0.1},
}


def perturb_physics(env, nominal, rng, profile):
    model = env.model
    for name, value in nominal.items():
        getattr(model, name)[:] = value
    mass = float(rng.uniform(*profile.get("mass_range", [1, 1])))
    model.body_mass[:] *= mass
    model.body_inertia[:] *= mass
    com = rng.uniform(-1, 1, 3) * np.array(profile.get("com_mm", [0, 0, 0])) / 1000
    model.body_ipos[env.chassis_id] += com
    gain = rng.uniform(*profile.get("gain_range", [1, 1]), size=2)
    model.actuator_gear[:, 0] *= gain
    friction = float(rng.uniform(*profile.get("friction_range", [1, 1])))
    model.geom_friction[:, 0] *= friction
    mujoco.mj_setConst(model, env.data)
    return {"mass_scale": mass, "com_shift_m": com.tolist(), "motor_gain": gain.tolist(),
            "friction_scale": friction, **profile}


class PerturbedEnv:
    """保留环境的真实 info/奖励，仅对输入、执行器和物理参数施加显式扰动。"""

    def __init__(self, env, profile):
        self.env = env
        self.profile = dict(profile)
        self.nominal = {name: getattr(env.model, name).copy() for name in
                        ("body_mass", "body_inertia", "body_ipos", "actuator_gear", "geom_friction")}
        self.parameters = {}

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def max_episode_steps(self):
        return self.env.max_episode_steps

    @max_episode_steps.setter
    def max_episode_steps(self, value):
        self.env.max_episode_steps = value

    def reset(self, *, seed=None, options=None):
        self.rng = np.random.default_rng(seed)
        p = self.profile
        self.parameters = perturb_physics(self.env, self.nominal, self.rng, p)
        observation, info = self.env.reset(seed=seed, options=options)
        self.action_queue = deque([np.zeros(2) for _ in range(p.get("action_delay_steps", 0))])
        self.sensor_queue = deque([observation.copy() for _ in range(p.get("sensor_delay_steps", 0) + 1)])
        self.motor_state = np.zeros(2)
        self.measurement_time = None
        self.measurement = None
        return self._measurement(observation, advance=True), info

    def _measurement(self, observation, *, advance=False):
        observation = observation.copy()
        # 指令与上一步动作是软件已知量，不随传感器排队延迟。
        if advance:
            self.sensor_queue.append(observation.copy())
            self.sensor_queue.popleft()
            delayed = self.sensor_queue[0]
            observation[:11] = delayed[:11]
            observation[:3] += self.rng.normal(0, self.profile.get("gravity_noise", 0), 3)
            observation[:3] /= max(np.linalg.norm(observation[:3]), 1e-9)
            observation[6:9] += self.rng.normal(0, self.profile.get("gyro_noise", 0), 3)
            observation[9:11] += self.rng.normal(0, self.profile.get("wheel_noise", 0), 2)
            self.measurement = observation[:11].copy()
        else:
            observation[:11] = self.measurement
        return observation

    def set_command(self, forward, turn):
        return self._measurement(self.env.set_command(forward, turn))

    def step(self, action):
        self.action_queue.append(np.asarray(action).copy())
        delayed = self.action_queue.popleft()
        tau = self.profile.get("motor_tau_s", 0)
        alpha = 1 if tau == 0 else -np.expm1(-self.env.dt / tau)
        self.motor_state += alpha * (delayed - self.motor_state)
        time = self.env.data.time
        self.env.data.xfrc_applied[self.env.chassis_id] = 0
        start = self.profile.get("push_start_s", 3)
        if start <= time < start + self.profile.get("push_duration_s", 0):
            heading = self.env.data.xmat[self.env.chassis_id].reshape(3, 3)[:, 0]
            self.env.data.xfrc_applied[self.env.chassis_id, :3] = heading * self.profile.get("push_n", 0)
        observation, reward, terminated, truncated, info = self.env.step(self.motor_state)
        return self._measurement(observation, advance=True), reward, terminated, truncated, info
