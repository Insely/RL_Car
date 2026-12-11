"""仅用于离线示范的特权参考。部署和播放不调用本模块。"""

import numpy as np
import mujoco


def augmented_gain(env, trim):
    delay = env.active_uncertainty.get("action_delay_steps", 0)
    tau = round(env.active_uncertainty.get("motor_tau_s", 0) / 0.002) * 0.002
    integral = env.controller.include_integral_features
    integral_weight = getattr(env, "teacher_integral_weight", 150.)
    velocity_weight = getattr(env, "teacher_velocity_weight", 80.)
    rate_weight = getattr(env, "teacher_rate_weight", 1.)
    torque_weight = getattr(env, "teacher_torque_weight", .5)
    key = (delay, tau, integral, env.controller.integral_leak_per_s, integral_weight, velocity_weight, rate_weight, torque_weight)
    if not hasattr(env, "teacher_gain_cache"):
        env.teacher_gain_cache = {}
    if key in env.teacher_gain_cache:
        return env.teacher_gain_cache[key]
    size = 5 + delay + int(integral)
    model = env.model
    data = mujoco.MjData(model)
    data.qpos[3:7] = [np.cos(trim / 2), 0, np.sin(trim / 2), 0]
    for _ in range(300):
        mujoco.mj_step(model, data)
    equilibrium = data.qpos.copy()
    software_alpha = 1 if env.controller.output_tau <= 0 else -np.expm1(-env.dt / env.controller.output_tau)
    motor_alpha = 1 if tau == 0 else -np.expm1(-env.dt / tau)
    gains = model.actuator_gear[:, 0] / env.nominal["actuator_gear"][:, 0]

    def transition(state, action):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = equilibrium
        angle = trim + state[0]
        data.qpos[3:7] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        data.qvel[0] = state[1]
        data.qvel[4] = state[2]
        data.qvel[env.wheel_dofs] = state[1] / env.controller.radius - state[2]
        sent = software_alpha * action + (1 - software_alpha) * state[3]
        delayed = state[5] if delay else sent
        motor = motor_alpha * delayed + (1 - motor_alpha) * state[4]
        data.ctrl[:] = motor / gains
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        rotation = data.xmat[env.chassis_id].reshape(3, 3)
        result = [np.arctan2(-rotation[2, 0], rotation[2, 2]) - trim,
                  data.qvel[0], data.sensor("body_gyro").data[1], sent, motor]
        if delay:
            result.extend([*state[6:5+delay], sent])
        if integral:
            result.append(np.exp(-env.controller.integral_leak_per_s * env.dt) * state[-1] + data.qvel[0] * env.dt)
        return np.asarray(result)

    epsilon = 1e-4
    a = np.zeros((size, size))
    for i in range(size):
        state = np.zeros(size)
        state[i] = epsilon
        a[:, i] = (transition(state, 0) - transition(-state, 0)) / (2 * epsilon)
    b = ((transition(np.zeros(size), epsilon) - transition(np.zeros(size), -epsilon)) / (2 * epsilon))[:, None]
    q = np.diag([30., velocity_weight, rate_weight, .01, .001] + [.001] * delay + ([integral_weight] if integral else []))
    r = np.array([[torque_weight]])
    p = q.copy()
    for _ in range(10000):
        gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        updated = q + a.T @ p @ (a - b @ gain)
        if np.max(abs(updated - p)) < 1e-9:
            break
        p = updated
    if not np.isfinite(gain).all():
        raise ValueError("Offline augmented LQR failed")
    env.teacher_gain_cache[key] = gain.ravel()
    return gain.ravel()


def expert_action(env, reference):
    info = env._info()
    c = env.controller
    rotation = env.data.xmat[env.chassis_id].reshape(3, 3)
    com = rotation.T @ (env.data.subtree_com[env.chassis_id] - env.data.xpos[env.chassis_id])
    trim = -np.arctan2(com[0], com[2])
    mass = float(env.model.body_mass.sum())
    slope = info["surface_slope"] if env.scene == "terrain" else 0.0
    feedforward = mass * 9.81 * c.radius * np.sin(slope) / (2 * env.config["torque_limit"])
    reference_trim = env.nominal_trim if c.include_integral_features else trim
    pitch_reference = reference_trim + np.arcsin(np.clip(c.radius * np.sin(slope) / max(com[2], 0.01), -0.5, 0.5))
    speed = c.radius * (env.data.qvel[env.wheel_dofs].mean() + env.data.sensor("body_gyro").data[1])
    target = c.filtered[0]
    if c.hold_anchor is not None:
        target += np.clip(-1.5 * (c.odometry - c.hold_anchor), -0.15, 0.15)
    rate = float(env.data.sensor("body_gyro").data[1])
    feedforward += float(env.model.dof_damping[env.wheel_dofs].mean()) * target / c.radius / env.config["torque_limit"]
    gain = env.model.actuator_gear[:, 0] / env.nominal["actuator_gear"][:, 0]
    # 离线参考显式包含软件滤波、发送队列和电机滞后；部署 actor 只看传感器历史。
    state = [info["pitch"] - pitch_reference, speed - target, rate,
             float(np.mean(c.last_command * gain)) - feedforward,
             float(np.mean(env.motor_state * gain)) - feedforward]
    state.extend(float(np.mean(value * gain)) - feedforward for value in env.action_queue)
    if c.include_integral_features:
        state.append(c.velocity_integral)
    common = feedforward - augmented_gain(env, trim) @ np.asarray(state)
    yaw_target = c.filtered[1]
    differential = np.interp(yaw_target, reference["yaw_rates"], reference["yaw_controls"])
    differential += 0.15 * (yaw_target - info["yaw_rate"])
    if c.include_integral_features:
        differential -= .05 * c.yaw_integral
    return np.clip(np.array([common - differential, common + differential]) / gain, -1, 1).astype(np.float32)


def body_axis_reference(env, reference=None):
    """离线地形示范：评分速度取真实车身 X 方向；部署端不调用。"""
    info, c = env._info(), env.controller
    gyro = env.data.sensor("body_gyro").data
    gain = env.model.actuator_gear[:, 0] / env.nominal["actuator_gear"][:, 0]
    if c.freefall:
        common = .4 * info["pitch"] + .075 * gyro[1]
        return np.clip(np.array([common, common]) / gain, -1, 1).astype(np.float32)
    rotation = env.data.xmat[env.chassis_id].reshape(3, 3)
    com = rotation.T @ (env.data.subtree_com[env.chassis_id] - env.data.xpos[env.chassis_id])
    trim = -np.arctan2(com[0], com[2])
    slope = info["surface_slope"] if env.scene == "terrain" else 0.
    target = c.filtered[0]
    if c.hold_anchor is not None:
        target += np.clip(-1.5 * (c.odometry-c.hold_anchor), -.15, .15)
    feedforward = env.model.body_mass.sum() * 9.81 * c.radius * np.sin(slope) / (2*env.config["torque_limit"])
    feedforward += env.model.dof_damping[env.wheel_dofs].mean() * target / c.radius / env.config["torque_limit"] / max(np.cos(info["pitch"]+slope), .65)
    pitch_reference = trim + np.arcsin(np.clip(c.radius*np.sin(slope)/com[2], -.5, .5))
    velocity_error = info["forward_velocity"]-target
    if getattr(env,"teacher_speed_reference_frame","body") == "equilibrium_projection":
        # Offline alternative: avoid asking the inner balance loop to chase the
        # instantaneous body-axis projection while it is still changing pitch.
        # At equilibrium this has exactly the same desired body-X speed.
        rolling = c.radius*(env.data.qvel[env.wheel_dofs].mean()+gyro[1])
        rolling_target = target/max(np.cos(pitch_reference+slope),.65)
        velocity_error = rolling-rolling_target
        damping = env.model.dof_damping[env.wheel_dofs].mean()/c.radius/env.config["torque_limit"]
        feedforward += damping*(rolling_target-target/max(np.cos(info["pitch"]+slope),.65))
    state = [info["pitch"]-pitch_reference, velocity_error, gyro[1],
             np.mean(c.last_command*gain)-feedforward, np.mean(env.motor_state*gain)-feedforward]
    state.extend(np.mean(value*gain)-feedforward for value in env.action_queue)
    if c.include_integral_features:
        # 示范使用真实 COM 平衡点；避免将按滚动速度积分的状态当作车身速度积分。
        state.append(0.)
    feedback = augmented_gain(env, trim).copy()
    feedback[:3] *= np.asarray(getattr(env,"teacher_feedback_scales",(1.,1.,1.)))
    common = feedforward - feedback @ state
    differential = 0. if reference is None else np.interp(c.filtered[1], reference["yaw_rates"], reference["yaw_controls"])
    differential += .15*(c.filtered[1]-info["yaw_rate"])
    return np.clip(np.array([common-differential, common+differential])/gain, -1, 1).astype(np.float32)
