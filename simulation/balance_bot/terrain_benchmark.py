"""分别测量坡面速度、落地速度偏差、恢复时间和实际通行结果。"""

import numpy as np

from .terrain_drive import TerrainDriveEnv, ROUTES
from .benchmark import benchmark_policy, SCENARIOS

TERRAIN_QUALITY_LIMITS = {"slope_middle_mae_m_s_max": .05, "landing_recovery_s_max": 1.5}


def terrain_goal_reached(env, route):
    """验收的路线终点还须处于相应高度和车道内，不能只看世界 X。"""
    goal = ROUTES[route][4]
    passed = env.data.qpos[0] > goal if route in ("uphill", "jump") else env.data.qpos[0] < goal
    height = .43 if route == "uphill" else .03
    return bool(passed and abs(env.data.qpos[1]-ROUTES[route][1]) < .2 and abs(env.data.qpos[2]-height) < .03)


def terrain_path_valid(route, data):
    lateral = float(np.max(abs(data[:, 2]-ROUTES[route][1])))
    height = .43 if route == "uphill" else .03
    crest_ok = route != "jump" or float(np.max(data[:, 3])) >= .18
    return bool(lateral < .2 and abs(data[-1, 3]-height) < .03 and crest_ok)


def benchmark_terrain(model, normalizer, seeds=(1000, 1001), config=None, env_factory=None):
    episodes, traces = [], {}
    frame_skip = normalizer.get_attr("frame_skip")[0]
    limits = normalizer.get_attr("command_limits")[0]
    rates = normalizer.get_attr("command_rates")[0]
    stopping = normalizer.get_attr("stopping")[0]
    slope_rate = normalizer.get_attr("slope_forward_rate")[0]
    target_speed = float(limits[0])
    for route in ("uphill", "downhill", "jump", "stairs_down"):
        envs = [(env_factory(scene="terrain", route=route, randomize_commands=False, max_episode_steps=5000)
                 if env_factory else TerrainDriveEnv(config=config, route=route, randomize_commands=False,
                               max_episode_steps=5000, frame_skip=frame_skip,
                               command_limits=limits, command_rates=rates, stopping=stopping, slope_forward_rate=slope_rate,
                               include_entry_feature=model.observation_space.shape != (24,))) for _ in seeds]
        observations = []
        for env, seed in zip(envs, seeds):
            rng = np.random.default_rng(seed)
            observations.append(env.reset(seed=seed, options={
                "command": (target_speed, 0),
                "spawn_offset": (rng.uniform(-0.04, 0.04), rng.uniform(-0.02, 0.02), rng.uniform(-0.01, 0.01)),
            })[0])
        done = [False] * len(seeds)
        records = [[] for _ in seeds]
        failed = [None] * len(seeds)
        goal_hold = np.zeros(len(seeds))
        dt = envs[0].dt
        try:
            for _ in range(round(8 / dt)):
                actions, _ = model.predict(normalizer.normalize_obs(np.asarray(observations)), deterministic=True)
                for i, env in enumerate(envs):
                    if done[i]:
                        continue
                    observations[i], _, ended, truncated, info = env.step(actions[i])
                    records[i].append([info["elapsed_seconds"], *env.data.qpos[:3],
                                       info["forward_velocity"], info["yaw_rate"], info["tilt"],
                                       info["grounded"], info["body_contact"], info["surface_slope"]])
                    passed = terrain_goal_reached(env, route)
                    if ended or truncated:
                        done[i] = True
                        failed[i] = info["termination_reason"]
                    else:
                        goal_hold[i] = goal_hold[i] + dt if passed and info["grounded"] else 0
                        # 高速落地后继续记录足够时长，不能刚到终点就截掉恢复过程。
                        hold_time = {"uphill": 0.2, "downhill": 0.4, "jump": 1.8, "stairs_down": 1.8}[route] if target_speed > 0.5 else 0
                        if passed and info["grounded"] and goal_hold[i] >= hold_time:
                            done[i] = True
                if all(done):
                    break
            for i, seed in enumerate(seeds):
                data = np.asarray(records[i])
                slope_mask = (np.abs(data[:, 9]) > 0.25) & (data[:, 7] > 0.5)
                # 分别报告完整坡段与坡中部；不把入坡瞬态藏在稳态指标里。
                middle = slope_mask.copy()
                if route in ("uphill", "downhill"):
                    middle &= (data[:, 1] >= 1.05) & (data[:, 1] <= 2.05)
                else:
                    middle &= (data[:, 1] >= 0.35) & (data[:, 1] <= 0.7)
                air = data[:, 7] < 0.5
                landing_indices = np.flatnonzero(air[:-1] & ~air[1:]) + 1
                landings = []
                for j in landing_indices:
                    start = j - 1
                    while start > 0 and air[start - 1]:
                        start -= 1
                    # 只统计至少腾空 50 ms、下降 30 mm 的落地；排除触地抖动。
                    if data[j, 0] < 0.8 or (j - start) * dt < 0.05 or data[start:j, 3].max() - data[j, 3] < 0.03:
                        continue
                    tail = data[j:, 4] - target_speed
                    inside = np.abs(tail) < 0.05
                    # 进入速度容差并连续保持 0.2 秒即算恢复，下一次落阶单独考核。
                    hold = round(0.2 / dt)
                    candidates = np.flatnonzero(np.convolve(inside.astype(int), np.ones(hold), mode="valid") >= hold) if len(tail) >= hold else []
                    window = data[j:min(j + round(0.3 / dt), len(data)), 4]
                    landings.append({"time": float(data[j, 0]), "speed_min_next_0_3s": float(window.min()),
                                     "speed_max_next_0_3s": float(window.max()),
                                     "airtime_s": float((j - start) * dt),
                                     "recovery_s": float(candidates[0] * dt) if len(candidates) else None})
                body_contacts = int(data[:, 8].sum())
                path_ok = terrain_path_valid(route, data)
                success = bool(done[i] and failed[i] is None and body_contacts == 0 and path_ok)
                ep = {"route": route, "seed": seed, "success": success,
                      "failure": failed[i] or ("timeout" if not done[i] else None),
                      "elapsed_s": float(data[-1, 0]), "max_tilt_deg": float(np.rad2deg(data[:, 6]).max()),
                      "body_contact_steps": body_contacts, "final_speed": float(data[-round(0.3 / dt):, 4].mean()),
                      "path_success": path_ok,
                      "max_lateral_deviation_m": float(np.max(abs(data[:,2]-ROUTES[route][1]))),
                      "max_axle_height_m": float(data[:,3].max()),
                      "slope_speed_min": float(data[slope_mask, 4].min()) if slope_mask.any() else None,
                      "slope_speed_max": float(data[slope_mask, 4].max()) if slope_mask.any() else None,
                      "target_speed": target_speed,
                      "slope_middle_mae": float(np.abs(data[middle, 4] - target_speed).mean()) if middle.any() else None,
                      "slope_middle_max_error": float(np.abs(data[middle, 4] - target_speed).max()) if middle.any() else None,
                      "landings": landings}
                slope_ok = ep["slope_middle_mae"] is None or ep["slope_middle_mae"] <= TERRAIN_QUALITY_LIMITS["slope_middle_mae_m_s_max"]
                recovery_ok = all(event["recovery_s"] is not None and event["recovery_s"] <= TERRAIN_QUALITY_LIMITS["landing_recovery_s_max"] for event in landings)
                if route in ("jump", "stairs_down"):
                    recovery_ok = recovery_ok and len(landings) >= (1 if route == "jump" else 2)
                ep["quality_success"] = bool(success and slope_ok and recovery_ok)
                episodes.append(ep)
                traces[f"{route}_{seed}"] = data
        finally:
            for env in envs:
                env.close()
    factory = (lambda **kw: env_factory(scene="flat", route="flat", **kw)) if env_factory else lambda **kw: TerrainDriveEnv(config=config, route="flat", frame_skip=frame_skip,
                                         command_limits=limits, command_rates=rates, stopping=stopping, slope_forward_rate=slope_rate,
                                         include_entry_feature=model.observation_space.shape != (24,), **kw)
    scenarios = [(name, forward * target_speed / 0.25, turn * float(limits[1]) / 0.5, duration)
                 for name, forward, turn, duration in SCENARIOS]
    flat, _ = benchmark_policy(model, normalizer, factory, seeds, scenarios)
    failures = sum(not ep["success"] for ep in episodes)
    ramp_errors = [ep["slope_middle_mae"] for ep in episodes if ep["slope_middle_mae"] is not None]
    full_ramp_errors = [max(abs(ep["slope_speed_min"] - target_speed), abs(ep["slope_speed_max"] - target_speed))
                        for ep in episodes if ep["slope_speed_min"] is not None]
    recovery = [event["recovery_s"] if event["recovery_s"] is not None else 4
                for ep in episodes for event in ep["landings"]]
    summary = {"passed": len(episodes) - failures, "episodes": len(episodes),
               "quality_passed": sum(ep["quality_success"] for ep in episodes),
               "flat_survived": flat["summary"]["survived"], "flat_episodes": len(seeds),
               "slope_middle_mae": float(np.mean(ramp_errors)) if ramp_errors else None,
               "max_tilt_deg": max(ep["max_tilt_deg"] for ep in episodes),
               "max_landing_recovery_s": max(recovery, default=None)}
    score = (1000 * failures + flat["score"] + 40 * np.mean(ramp_errors or [0])
             + 10 * np.mean(full_ramp_errors or [0]) + np.mean(recovery or [0]))
    return {"protocol_version": 3, "quality_limits": TERRAIN_QUALITY_LIMITS,
            "summary": summary, "score": float(score), "episodes": episodes, "flat": flat}, traces
