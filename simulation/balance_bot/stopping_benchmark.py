"""停车专项评估：区分制动滑行与已经停稳后继续漂移，不修改物理速度。"""

import numpy as np

from .terrain_drive import TerrainDriveEnv
from .benchmark import _settling_time


def benchmark_stopping(model, normalizer, config=None, seeds=(1000,),
                       cases=("flat_forward", "flat_backward", "slope_forward", "slope_downhill"), hold_seconds=8, speed=None):
    limits = normalizer.get_attr("command_limits")[0]
    rates = normalizer.get_attr("command_rates")[0]
    stopping = normalizer.get_attr("stopping")[0]
    frame_skip = normalizer.get_attr("frame_skip")[0]
    slope_rate = normalizer.get_attr("slope_forward_rate")[0]
    speed = float(limits[0]) if speed is None else float(speed)
    if not 0 < speed <= limits[0]:
        raise ValueError("Test speed exceeds policy limits")
    episodes, traces = [], {}
    for case in cases:
        route = "uphill" if case == "slope_forward" else "downhill" if case == "slope_downhill" else "flat"
        command = -speed if case == "flat_backward" else speed
        envs = [TerrainDriveEnv(config=config, route=route, randomize_commands=False,
                                frame_skip=frame_skip, max_episode_steps=20000,
                                command_limits=limits, command_rates=rates, stopping=stopping, slope_forward_rate=slope_rate,
                                include_entry_feature=model.observation_space.shape != (24,)) for _ in seeds]
        obs = [env.reset(seed=seed, options={"command": (command, 0)})[0] for env, seed in zip(envs, seeds)]
        records = [[] for _ in seeds]
        failures = [None] * len(seeds)
        done = [False] * len(seeds)
        stop_at = [None] * len(seeds)
        origins = [None] * len(seeds)
        dt = envs[0].dt
        try:
            for _ in range(round((hold_seconds + 7) / dt)):
                for i, env in enumerate(envs):
                    if done[i] or stop_at[i] is not None:
                        continue
                    ready = env.data.qpos[0] >= 1.4 if route == "uphill" else env.data.qpos[0] <= 1.6 if route == "downhill" else env.data.time >= 3
                    if ready:
                        stop_at[i] = float(env.data.time)
                        origins[i] = env.data.qpos[:2].copy()
                        obs[i] = env.set_command(0, 0)
                actions, _ = model.predict(normalizer.normalize_obs(np.asarray(obs)), deterministic=True)
                for i, env in enumerate(envs):
                    if done[i]:
                        continue
                    obs[i], _, ended, truncated, info = env.step(actions[i])
                    records[i].append([info["elapsed_seconds"], *env.data.qpos[:3],
                                       info["forward_velocity"], info["yaw_rate"], info["tilt"],
                                       env.command[0], info.get("hold_active", False),
                                       info.get("stop_position_error", 0), info["body_contact"]])
                    if ended or truncated:
                        done[i] = True
                        failures[i] = info["termination_reason"]
                    elif stop_at[i] is not None and env.data.time - stop_at[i] >= hold_seconds:
                        done[i] = True
                if all(done):
                    break
            for i, seed in enumerate(seeds):
                data = np.asarray(records[i])
                row = {"case": case, "seed": seed, "speed": speed, "failure": failures[i],
                       "success": bool(done[i] and failures[i] is None and stop_at[i] is not None),
                       "max_tilt_deg": float(np.rad2deg(data[:, 6]).max()),
                       "collision_steps": int(data[:, 10].sum())}
                if stop_at[i] is not None:
                    stopped = data[data[:, 0] > stop_at[i]]
                    settling = _settling_time(stopped[:, 4], dt, 0.02)
                    late = stopped[stopped[:, 0] >= stop_at[i] + 2]
                    tail = stopped[-round(1 / dt):]
                    positions = np.vstack([origins[i], stopped[:, 1:3]])
                    increments = np.linalg.norm(np.diff(positions, axis=0), axis=1)
                    row.update({"stop_command_time": stop_at[i], "stop_settle_s": settling,
                                "braking_distance_m": float(increments[:round(settling / dt)].sum()) if settling is not None else None,
                                "net_stopping_distance_m": float(np.linalg.norm(stopped[-1, 1:3] - origins[i])),
                                "drift_after_2s_m": float(np.linalg.norm(late[-1, 1:3] - late[0, 1:3])) if len(late) else None,
                                "max_drift_after_2s_m": float(np.linalg.norm(late[:, 1:3] - late[0, 1:3], axis=1).max()) if len(late) else None,
                                "residual_speed_mean": float(np.abs(tail[:, 4]).mean()),
                                "residual_speed_max": float(np.abs(tail[:, 4]).max())})
                episodes.append(row)
                traces[f"{case}_{seed}"] = data
        finally:
            for env in envs:
                env.close()
    valid = [row for row in episodes if row.get("stop_settle_s") is not None]
    failures = sum(not row["success"] for row in episodes)
    summary = {"passed": len(episodes) - failures, "episodes": len(episodes),
               "stop_settle_mean_s": float(np.mean([r["stop_settle_s"] for r in valid])) if valid else None,
               "braking_distance_mean_m": float(np.mean([r["braking_distance_m"] for r in valid])) if valid else None,
               "max_drift_after_2s_m": max([r["max_drift_after_2s_m"] for r in valid], default=None),
               "residual_speed_mean": float(np.mean([r["residual_speed_mean"] for r in valid])) if valid else None}
    score = (1000 * failures + 100 * (len(episodes) - len(valid))
             + 3 * (summary["stop_settle_mean_s"] or 0) + 10 * (summary["braking_distance_mean_m"] or 0)
             + 500 * (summary["max_drift_after_2s_m"] or 0) + 50 * (summary["residual_speed_mean"] or 0))
    return {"summary": summary, "episodes": episodes, "score": float(score), "hold_seconds": hold_seconds}, traces
