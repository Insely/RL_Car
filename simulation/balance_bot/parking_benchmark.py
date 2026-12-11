"""真实零指令停车和半坡起步评估；不修改仿真状态或动作。"""

import numpy as np

from .terrain_drive import TerrainDriveEnv


def benchmark_parking(model, normalizer, config=None, seeds=(1000, 1001), env_factory=None):
    settings = {key: normalizer.get_attr(key)[0] for key in
                ("frame_skip", "command_limits", "command_rates", "stopping", "slope_forward_rate")} if env_factory is None else {}
    episodes, traces = [], {}
    for case, route in (("platform_hold", "platform_hold"), ("step_hold", "step_hold"),
                        ("slope_restart", "slope_start")):
        envs = [(env_factory(scene="terrain", route=route, randomize_commands=False, max_episode_steps=10000)
                 if env_factory else TerrainDriveEnv(config=config, route=route, randomize_commands=False,
                                                     max_episode_steps=10000, **settings)) for _ in seeds]
        observations = [env.reset(seed=seed, options={"pitch": 0, "command": (0, 0)})[0]
                        for env, seed in zip(envs, seeds)]
        records = [[] for _ in seeds]
        done = [False] * len(seeds)
        reasons = [None] * len(seeds)
        reached = [False] * len(seeds)
        try:
            for _ in range(round(8 / envs[0].dt)):
                for i, env in enumerate(envs):
                    if not done[i] and case == "slope_restart" and env.data.time >= 3 and env.command[0] == 0:
                        observations[i] = env.set_command(float(env.command_limits[0]), 0)
                actions, _ = model.predict(normalizer.normalize_obs(np.asarray(observations)), deterministic=True)
                for i, env in enumerate(envs):
                    if done[i]:
                        continue
                    observations[i], _, ended, truncated, info = env.step(actions[i])
                    records[i].append([env.data.time, *env.data.qpos[:2], info["pitch"], info["roll"],
                                       info["yaw_rate"], info["forward_velocity"], env.command[0],
                                       info.get("filtered_target_forward", env.command[0]), info["body_contact"]])
                    if ended or truncated:
                        done[i] = True
                        reasons[i] = info["termination_reason"]
                    elif case == "slope_restart" and env.data.qpos[0] >= 2.7:
                        reached[i] = done[i] = True
                if all(done):
                    break
            for i, seed in enumerate(seeds):
                data = np.asarray(records[i])
                held = data[(data[:, 0] >= 2) & (data[:, 7] == 0)]
                pitch_range = float(np.ptp(np.rad2deg(held[:, 3]))) if len(held) else None
                drift = float(np.linalg.norm(held[:, 1:3] - held[0, 1:3], axis=1).max()) if len(held) else None
                contacts = int(data[:, 9].sum())
                survived = reasons[i] is None
                success = (survived and contacts == 0 and pitch_range is not None and pitch_range < 2
                           and drift < 0.02 and (case != "slope_restart" or reached[i]))
                episodes.append({"case": case, "seed": int(seed), "success": bool(success),
                                 "termination_reason": reasons[i], "elapsed_s": float(data[-1, 0]),
                                 "hold_pitch_range_deg": pitch_range, "hold_drift_m": drift,
                                 "body_contact_steps": contacts,
                                 "max_tilt_deg": float(np.rad2deg(np.arccos(np.clip(
                                     np.cos(data[:, 3]) * np.cos(data[:, 4]), -1, 1))).max())})
                traces[f"{case}_{seed}"] = data
        finally:
            for env in envs:
                env.close()
    failures = sum(not row["success"] for row in episodes)
    summary = {"passed": len(episodes) - failures, "episodes": len(episodes),
               "max_hold_pitch_range_deg": max((row["hold_pitch_range_deg"] or 0) for row in episodes),
               "max_hold_drift_m": max((row["hold_drift_m"] or 0) for row in episodes)}
    return {"summary": summary, "episodes": episodes,
            "score": 1000 * failures + summary["max_hold_pitch_range_deg"]
                     + 100 * summary["max_hold_drift_m"]}, traces
