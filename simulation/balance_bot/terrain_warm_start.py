"""地形策略的离线示范：坡面重力补偿、腾空姿态控制及网络热启动。

参考反馈只用来生成训练数据；训练后的播放由策略网络独立执行。
"""

import numpy as np
import torch


def terrain_reference_actions(observations, reference):
    obs = np.atleast_2d(observations)
    limits = reference.get("command_limits", [0.5, 0.8])
    target = obs[:, 13] * limits[0]
    turn = obs[:, 14] * limits[1]
    requested_speed = obs[:, 25] * limits[0] if obs.shape[1] >= 27 else target.copy()
    if obs.shape[1] == 30:
        stopping = reference["stopping"]
        correction = np.clip(-stopping["hold_gain"] * obs[:, 27],
                             -stopping["hold_max_speed"], stopping["hold_max_speed"])
        target += correction * (obs[:, 29] > 0.5)
    slope = obs[:, 18].copy()
    # 用前方 120 mm 的高度变化提前准备进入/离开斜坡。
    # 200 mm 台阶和落差不当成斜坡，避免把竖直落差误读成陡坡。
    height_change = obs[:, 20] - obs[:, 21]
    preview_slope = np.arctan2(height_change, 0.12)
    gradual = np.abs(height_change) < 0.055
    preview_weight = reference.get("preview_weight", 0.6)
    slope[gradual] = (1 - preview_weight) * slope[gradual] + preview_weight * preview_slope[gradual]
    if reference.get("static_actual_slope", False):
        # 零目标时补偿当前位置的重力，不因为前方有坡而产生预行驶倾向。
        static = np.abs(requested_speed) < 1e-6
        slope[static] = obs[static, 18]
    long_change = obs[:, 20] - obs[:, 22]
    approach = np.maximum(0, np.arctan2(long_change, 0.3) - obs[:, 18])
    approach[np.abs(long_change) > 0.12] = 0
    target += reference.get("approach_boost", 0.0) * approach * (np.abs(requested_speed) > 1e-6)
    # 沿坡所需牵引力由两轮承担；相应机身前倾角平衡电机的反作用力矩。
    torque = reference["total_mass"] * 9.81 * 0.03 * np.sin(slope) / 2
    common_feedforward = torque / reference["torque_limit"]
    pitch_reference = np.arcsin(np.clip(2 * torque / reference["gravity_moment"], -0.5, 0.5))
    pitch_reference += reference.get("equilibrium_pitch", 0.0)
    pitch = np.arctan2(-obs[:, 0], obs[:, 2])
    states = np.column_stack([
        pitch - pitch_reference, obs[:, 3] - target,
        obs[:, 7], obs[:, 11:13].mean(axis=1) - common_feedforward,
    ])
    common = common_feedforward - states @ np.asarray(reference["gain"])
    raw_turn = obs[:, 26] * limits[1] if obs.shape[1] >= 27 else turn
    flat_stop = (np.abs(requested_speed) < 1e-6) & (np.abs(raw_turn) < 1e-6) & (np.abs(slope) < 0.05)
    common -= np.asarray(reference["gain"])[1] * (reference.get("flat_brake_gain_scale", 1.0) - 1) * states[:, 1] * flat_stop
    if obs.shape[1] >= 25:
        entry = obs[:, 24]
    else:
        entry = ((np.abs(obs[:, 18]) < 0.01) & (height_change < 0.055)).astype(float)
        entry *= np.clip((height_change - reference.get("entry_threshold", 0.032)) / 0.002, 0, 1)
    common += reference.get("entry_kick", 0.0) * entry * (np.abs(requested_speed) > 1e-6)
    airborne = np.sum(obs[:, 16:18], axis=1) < 0.5
    # 腾空时不能靠地面牵引修正水平速度；优先保姿态，避免无效追速导致轮速失控。
    common[airborne] = 2.0 * pitch[airborne] + 0.2 * obs[airborne, 7]
    yaw = np.sum(obs[:, :3] * obs[:, 6:9], axis=1)
    diff = np.interp(turn, reference["yaw_rates"], reference["yaw_controls"]) + 0.375 * (turn - yaw)
    return np.clip(np.column_stack([common - diff, common + diff]), -1, 1).astype(np.float32)


def pretrain_terrain(model, normalizer, reference, seed=42, updates=10000):
    generator = np.random.default_rng(seed)
    normalizer.reset()
    samples = []
    # 固定收集 60 秒/环境，改变控制频率时仍覆盖相同的物理时长。
    for step in range(round(60 / normalizer.get_attr("dt")[0])):
        raw = normalizer.get_original_obs().copy()
        samples.append(raw)
        actions = terrain_reference_actions(raw, reference)
        actions += generator.normal(0, 0.004, actions.shape)
        normalizer.step(np.clip(actions, -1, 1))
    samples = np.concatenate(samples)
    if samples.shape[1] == 30:
        # 增加长时间停车示范，不只练短暂经过零速。
        normalizer.env_method("set_training_route", "flat")
        normalizer.reset()
        stop_samples = []
        dt = normalizer.get_attr("dt")[0]
        for step in range(round(40 / dt)):
            phase = (step * dt) % 16
            limits_speed = reference["command_limits"][0]
            speed = limits_speed if phase < 3 else 0 if phase < 8 else -limits_speed if phase < 11 else 0
            raw = np.asarray(normalizer.env_method("set_command", speed, 0))
            stop_samples.append(raw)
            actions = terrain_reference_actions(raw, reference)
            normalizer.step(actions)
        normalizer.env_method("set_training_route", None)
        samples = np.concatenate([samples, np.concatenate(stop_samples)])
        # 额外练习坡中刹停与保持，避免只会在平地停止。
        normalizer.env_method("set_training_route", "uphill")
        normalizer.reset()
        slope_samples = []
        for step in range(round(20 / dt)):
            speed = limits_speed if (step * dt) % 10 < 2.2 else 0
            raw = np.asarray(normalizer.env_method("set_command", speed, 0))
            slope_samples.append(raw)
            normalizer.step(terrain_reference_actions(raw, reference))
        normalizer.env_method("set_training_route", None)
        samples = np.concatenate([samples, np.concatenate(slope_samples)])
        normalizer.env_method("set_training_route", "downhill")
        normalizer.reset()
        downhill_samples = []
        for step in range(round(20 / dt)):
            speed = limits_speed if (step * dt) % 10 < 2.0 else 0
            raw = np.asarray(normalizer.env_method("set_command", speed, 0))
            downhill_samples.append(raw)
            normalizer.step(terrain_reference_actions(raw, reference))
        normalizer.env_method("set_training_route", None)
        samples = np.concatenate([samples, np.concatenate(downhill_samples)])
        # 高台边缘和台阶顶面的预瞄高度与平地不同，必须采集真实停车状态。
        # 不改观测、不锁姿态，由同一套离线反馈生成标签。
        for route in ("platform_hold", "step_hold", "slope_start"):
            normalizer.env_method("set_training_route", route)
            normalizer.reset()
            parked_samples = []
            for _ in range(round(20 / dt)):
                raw = normalizer.get_original_obs().copy()
                parked_samples.append(raw)
                normalizer.step(terrain_reference_actions(raw, reference))
            samples = np.concatenate([samples, np.concatenate(parked_samples)])
        normalizer.env_method("set_training_route", None)
    minimum_std = np.array([0.15, 0.1, 0.1, 0.65, 0.15, 0.5, 0.5, 1.5, 1.5,
                            1, 1, 0.5, 0.5, 0.6, 0.6, 1, 0.5, 0.5, 0.3,
                            0.3, 0.3, 0.3, 0.3, 0.3, 0.5])
    if samples.shape[1] >= 27:
        minimum_std = np.append(minimum_std, [0.6, 0.6])
    if samples.shape[1] == 30:
        minimum_std = np.append(minimum_std, [0.05, 0.05, 0.5])
    normalizer.obs_rms.var = np.maximum(normalizer.obs_rms.var, minimum_std ** 2)
    augmented = np.repeat(samples, 2, axis=0)
    wide = np.arange(len(augmented)) % 2 == 0
    augmented[:, 0] += generator.normal(0, np.where(wide, 0.12, 0.025))
    augmented[:, 0] = np.clip(augmented[:, 0], -0.55, 0.55)
    augmented[:, 1] += generator.normal(0, 0.015, len(augmented))
    augmented[:, 2] = np.sqrt(np.maximum(0.1, 1 - np.square(augmented[:, :2]).sum(axis=1)))
    augmented[:, 3] += generator.normal(0, np.where(wide, 0.25, 0.08))
    augmented[:, 7] += generator.normal(0, np.where(wide, 1.2, 0.25))
    augmented[:, 8] += generator.normal(0, 0.25, len(augmented))
    augmented[:, 11:13] = np.clip(augmented[:, 11:13] + generator.normal(0, 0.15, (len(augmented), 2)), -1, 1)
    if samples.shape[1] == 30:
        active = augmented[:, 29] > 0.5
        augmented[active, 27:29] += generator.normal(0, 0.035, (int(active.sum()), 2))
    # 原始轨迹重复一次，增加低误差、实际可达状态在监督训练中的占比。
    raw = np.concatenate([samples, samples, augmented])
    inputs = torch.as_tensor(normalizer.normalize_obs(raw), device=model.device)
    targets = torch.as_tensor(terrain_reference_actions(raw, reference), device=model.device)
    parameters = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=0.0007)
    for update in range(updates):
        indices = torch.as_tensor(generator.integers(len(inputs), size=1024), device=model.device)
        prediction = model.policy._predict(inputs[indices], deterministic=True)
        # 大动作接近饱和时，Tanh 只能渐近逼近 ±1；额外关注日常小动作的精度。
        weight = torch.where(targets[indices].abs() < 0.8, 3., 1.)
        weight *= torch.where(inputs[indices, 24:25] > 0.1, 8., 1.)
        loss = (torch.square(prediction - targets[indices]) * weight).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % 1000 == 0:
            print(f"TERRAIN_WARM_START update={update} loss={loss.item():.7f}", flush=True)
    normalizer.training = False
    return {"demonstration_samples": len(samples), "supervised_samples": len(raw),
            "supervised_updates": updates, "final_batch_loss": float(loss.item()),
            "minimum_observation_std": minimum_std.tolist()}
