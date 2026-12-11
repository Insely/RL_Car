"""离线示范热启动：由当前仿真模型计算反馈示范，再让策略网络拟合。

示范只在训练前使用；播放和评估不调用本模块的反馈函数，仍只有策略网络控制。
"""

import numpy as np
import mujoco
import torch


def identify_reference(env, yaw_magnitudes=(0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 0.9)):
    env.reset(seed=123, options={"pitch": 0, "command": (0, 0)})
    # CAD 重心可能偏离车身竖轴。先让整车重心位于轮轴正上方，
    # 避免无控制落稳阶段已倒下，却继续在倾倒状态辨识动力学。
    com = env.data.subtree_com[env.chassis_id] - env.data.xpos[env.chassis_id]
    equilibrium_pitch = float(-np.arctan2(com[0], com[2]))
    env.reset(seed=123, options={"pitch": equilibrium_pitch, "command": (0, 0)})
    env.data.qvel.fill(0)
    for _ in range(300):
        mujoco.mj_step(env.model, env.data)
    equilibrium = env.data.qpos.copy()
    alpha = env.config["action_alpha"]

    def transition(state, control):
        mujoco.mj_resetData(env.model, env.data)
        env.data.qpos[:] = equilibrium
        angle, speed, rate, previous = state
        pitch = equilibrium_pitch + angle
        env.data.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
        env.data.qvel.fill(0)
        env.data.qvel[0] = speed
        env.data.qvel[4] = rate
        env.data.qvel[env.wheel_dofs] = speed / 0.03 - rate
        applied = alpha * control + (1 - alpha) * previous
        env.data.ctrl[:] = applied
        mujoco.mj_forward(env.model, env.data)
        mujoco.mj_step(env.model, env.data, nstep=env.frame_skip)
        mujoco.mj_forward(env.model, env.data)
        info = env._info()
        return np.array([info["pitch"] - equilibrium_pitch, info["forward_velocity"], env.data.sensor("body_gyro").data[1], applied])

    # 用微小扰动近似离散动力学，并迭代求解 LQR 的 Riccati 方程。
    epsilon = 1e-4
    A = np.zeros((4, 4))
    for i in range(4):
        x = np.zeros(4)
        x[i] = epsilon
        A[:, i] = (transition(x, 0) - transition(-x, 0)) / (2 * epsilon)
    B = ((transition(np.zeros(4), epsilon) - transition(np.zeros(4), -epsilon)) / (2 * epsilon))[:, None]
    Q = np.diag([20.0, 100.0, 1.0, 0.01])
    R = np.array([[0.1]])
    P = Q.copy()
    for _ in range(10000):
        gain = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        updated = Q + A.T @ P @ (A - B @ gain)
        if np.max(np.abs(updated - P)) < 1e-10:
            break
        P = updated
    reference = {"gain": gain.ravel().tolist(), "equilibrium_pitch": equilibrium_pitch,
                 "torque_limit": env.config["torque_limit"],
                 "yaw_rates": [0.0], "yaw_controls": [0.0]}
    # 圆柱轮胎的接触会形成非线性的转向阻力，用仿真标定稳态扭矩映射。
    rates, controls = [0.0], [0.0]
    for direction in (-1, 1):
        for magnitude in yaw_magnitudes:
            env.reset(seed=123, options={"pitch": equilibrium_pitch, "command": (0, 0)})
            env.data.qvel.fill(0)
            values = []
            # 不同控制频率下都标定 3 秒，并取最后 1 秒的稳态数据。
            calibration_steps = round(3 / env.dt)
            tail_steps = round(1 / env.dt)
            for step in range(calibration_steps):
                info = env._info()
                x = np.array([info["pitch"] - equilibrium_pitch, info["forward_velocity"],
                              env.data.sensor("body_gyro").data[1], env._last_action.mean()])
                common = -float(gain.ravel() @ x)
                diff = magnitude * direction
                _, _, ended, _, info = env.step(np.clip([common - diff, common + diff], -1, 1))
                if ended:
                    break
                if step >= calibration_steps - tail_steps:
                    values.append(info["yaw_rate"])
            if values:
                rates.append(float(np.mean(values)))
                controls.append(float(diff))
    order = np.argsort(rates)
    reference["yaw_rates"] = np.asarray(rates)[order].tolist()
    reference["yaw_controls"] = np.asarray(controls)[order].tolist()
    return reference


def reference_actions(observations, reference):
    obs = np.atleast_2d(observations)
    target = obs[:, 13] * 0.25
    turn = obs[:, 14]
    feedforward = 0.0002 * target / 0.03 / reference["torque_limit"]
    states = np.column_stack([
        np.arctan2(-obs[:, 0], obs[:, 2]) - reference.get("equilibrium_pitch", 0.0), obs[:, 3] - target,
        obs[:, 7], obs[:, 11:13].mean(axis=1) - feedforward,
    ])
    common = feedforward - states @ np.asarray(reference["gain"])
    yaw = np.sum(obs[:, :3] * obs[:, 6:9], axis=1)
    diff = np.interp(turn, reference["yaw_rates"], reference["yaw_controls"]) + 0.375 * (turn - yaw)
    return np.clip(np.column_stack([common - diff, common + diff]), -1, 1).astype(np.float32)


def pretrain_policy(model, normalizer, reference, seed=42, updates=5000):
    generator = np.random.default_rng(seed)
    normalizer.reset()
    samples = []
    # 先收集示范轨迹，校准观测和奖励的均值/方差。
    scripted = [(0, 0), (0.25, 0), (-0.25, 0), (0.25, 0), (0, 1), (0, -1), (0.2, -0.75), (-0.2, 0.75)]
    for step in range(7000):
        if step >= 5000:
            # 明确覆盖直接反向，而不只依赖随机指令碰巧产生这种过渡。
            command = scripted[((step - 5000) // 200) % len(scripted)]
            raw = np.asarray(normalizer.env_method("set_command", *command))
        else:
            raw = normalizer.get_original_obs().copy()
        samples.append(raw)
        normalizer.step(reference_actions(raw, reference))
    samples = np.concatenate(samples)
    # 好示范的倾角通常很小，若直接用极小方差缩放，反向时的大倾角会被裁剪。
    # 设定合理的最小尺度，保留接近终止角度时的状态信息。
    minimum_std = np.array([0.1, 0.1, 0.1, 0.35, 0.1, 0.1, 0.5, 1.0, 1.5,
                            0.4, 0.4, 0.5, 0.5, 0.6, 0.6])
    normalizer.obs_rms.var = np.maximum(normalizer.obs_rms.var, minimum_std ** 2)
    # 添加附近状态，避免网络只记住示范轨迹，对小偏差没有恢复能力。
    augmented = np.repeat(samples, 4, axis=0)
    wide = np.arange(len(augmented)) % 2 == 0
    augmented[:, 0] += generator.normal(0, np.where(wide, 0.08, 0.018))
    augmented[:, 0] = np.clip(augmented[:, 0], -0.55, 0.55)
    augmented[:, 2] = np.sqrt(np.maximum(0.1, 1 - np.square(augmented[:, :2]).sum(axis=1)))
    augmented[:, 3] += generator.normal(0, np.where(wide, 0.15, 0.04))
    augmented[:, 7] += generator.normal(0, np.where(wide, 0.8, 0.15))
    augmented[:, 8] += generator.normal(0, np.where(wide, 0.4, 0.1))
    augmented[:, 11:13] += generator.normal(0, 0.25, (len(augmented), 2))
    augmented[:, 11:13] = np.clip(augmented[:, 11:13], -1, 1)
    raw = np.concatenate([samples, augmented])
    inputs = torch.as_tensor(normalizer.normalize_obs(raw), device=model.device)
    targets = torch.as_tensor(reference_actions(raw, reference), device=model.device)
    actor_parameters = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    optimizer = torch.optim.Adam(actor_parameters, lr=0.001)
    for update in range(updates):
        indices = torch.as_tensor(generator.integers(len(inputs), size=1024), device=model.device)
        predicted = model.policy._predict(inputs[indices], deterministic=True)
        loss = torch.square(predicted - targets[indices]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % 1000 == 0:
            print(f"WARM_START update={update} mse={loss.item():.7f}", flush=True)
    # 固定校准后的缩放，让 PPO 微调时不会因均值/方差漂移而改变反馈增益。
    normalizer.training = False
    return {"demonstration_samples": len(samples), "augmented_samples": len(raw),
            "supervised_updates": updates, "final_batch_mse": float(loss.item()),
            "minimum_observation_std": minimum_std.tolist()}
