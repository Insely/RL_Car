"""用真实速度误差和阶跃响应评估策略，不能用“不倒”代替“听指令”。"""

import numpy as np


SCENARIOS = [
    ("idle", 0.0, 0.0, 2.0),
    ("forward_slow", 0.1, 0.0, 3.0), ("stop_forward_slow", 0.0, 0.0, 2.0),
    ("backward_slow", -0.1, 0.0, 3.0), ("stop_backward_slow", 0.0, 0.0, 2.0),
    ("forward", 0.25, 0.0, 3.0), ("stop_forward", 0.0, 0.0, 3.0),
    ("backward", -0.25, 0.0, 3.0), ("stop_backward", 0.0, 0.0, 3.0),
    ("left", 0.0, 0.5, 3.0), ("stop_left", 0.0, 0.0, 2.0),
    ("right", 0.0, -0.5, 3.0), ("stop_right", 0.0, 0.0, 2.0),
    ("forward_left", 0.15, 0.5, 3.0), ("stop_forward_left", 0.0, 0.0, 3.0),
    ("backward_right", -0.15, -0.5, 3.0), ("stop_backward_right", 0.0, 0.0, 3.0),
]

STRESS_SCENARIOS = [
    ("idle", 0.0, 0.0, 2.0),
    ("forward", 0.25, 0.0, 2.0), ("backward", -0.25, 0.0, 2.0),
    ("forward_again", 0.25, 0.0, 2.0), ("stop_forward", 0.0, 0.0, 3.0),
    ("left_fast", 0.0, 1.0, 2.0), ("right_fast", 0.0, -1.0, 2.0),
    ("stop_turn", 0.0, 0.0, 3.0),
    ("forward_right", 0.2, -0.75, 3.0), ("backward_left", -0.2, 0.75, 3.0),
    ("stop_backward", 0.0, 0.0, 3.0), ("idle_long", 0.0, 0.0, 20.0),
]


def _settling_time(error, dt, tolerance):
    inside = np.abs(error) <= tolerance
    # 进入容差后一直保持到本段结束，并且至少保持 0.5 秒。
    permanent = np.logical_and.accumulate(inside[::-1])[::-1]
    candidates = np.flatnonzero(permanent & (np.arange(len(error)) <= len(error) - int(0.5 / dt)))
    return float((candidates[0] + 1) * dt) if len(candidates) else None


def benchmark_policy(model, normalizer, env_factory, seeds=(1000, 1001), scenarios=None):
    envs = [env_factory(randomize_commands=False, max_episode_steps=10000) for _ in seeds]
    sequence = SCENARIOS if scenarios is None else scenarios
    # 用物理时长设置上限：500 Hz 下 10000 步只有 20 秒，需覆盖完整序列。
    for env in envs:
        env.max_episode_steps = max(env.max_episode_steps, round(sum(s[3] for s in sequence) / env.dt) + 1)
    observations = [env.reset(seed=seed, options={"command": (0, 0)})[0] for env, seed in zip(envs, seeds)]
    alive = np.ones(len(envs), dtype=bool)
    episodes = [{"seed": int(seed), "segments": [], "failure": None} for seed in seeds]
    traces = [[] for _ in seeds]
    try:
        for name, forward, turn, duration in sequence:
            if not alive.any():
                break
            records = [[] for _ in envs]
            for i, env in enumerate(envs):
                if alive[i]:
                    observations[i] = env.set_command(forward, turn)
            for _ in range(round(duration / envs[0].dt)):
                if not alive.any():
                    break
                actions, _ = model.predict(normalizer.normalize_obs(np.asarray(observations)), deterministic=True)
                for i, env in enumerate(envs):
                    if not alive[i]:
                        continue
                    obs, _, terminated, truncated, info = env.step(actions[i])
                    observations[i] = obs
                    if terminated or truncated:
                        alive[i] = False
                        episodes[i]["failure"] = {"segment": name, "reason": info.get("termination_reason")}
                    records[i].append([info["forward_velocity"], info["yaw_rate"], info["tilt"],
                                       *env.data.qpos[:2], info["pitch"], float(info.get("body_contact", False))])
                    traces[i].append([
                        info["elapsed_seconds"], forward, info["forward_velocity"],
                        turn, info["yaw_rate"], info["tilt"],
                    ])
            for i, values in enumerate(records):
                if not values:
                    continue
                values = np.asarray(values)
                tail = values[-round(0.5 / envs[i].dt):]
                segment = {
                    "name": name, "target_forward": forward, "target_turn": turn,
                    "forward_mae": float(np.abs(tail[:, 0] - forward).mean()),
                    "turn_mae": float(np.abs(tail[:, 1] - turn).mean()),
                    "mean_forward": float(tail[:, 0].mean()), "mean_turn": float(tail[:, 1].mean()),
                    "forward_settle_s": _settling_time(values[:, 0] - forward, envs[i].dt, 0.02),
                    "turn_settle_s": _settling_time(values[:, 1] - turn, envs[i].dt, 0.1),
                    "max_tilt_deg": float(np.rad2deg(values[:, 2]).max()),
                    "body_contact_steps": int(values[:, 6].sum()),
                }
                if forward == 0 and turn == 0 and len(values) > round(2.5 / envs[i].dt):
                    parked = values[round(2 / envs[i].dt):]
                    segment["parked_pitch_range_deg"] = float(np.rad2deg(np.ptp(parked[:, 5])))
                    segment["parked_max_displacement_m"] = float(np.linalg.norm(parked[:, 3:5] - parked[0, 3:5], axis=1).max())
                settled = segment["forward_settle_s"]
                segment["distance_until_speed_settled_m"] = (
                    float(np.abs(values[:round(settled / envs[i].dt), 0]).sum() * envs[i].dt)
                    if settled is not None else None
                )
                segment["joint_settle_s"] = (
                    max(segment["forward_settle_s"], segment["turn_settle_s"])
                    if segment["forward_settle_s"] is not None and segment["turn_settle_s"] is not None else None
                )
                episodes[i]["segments"].append(segment)
        segments = [s for e in episodes for s in e["segments"]]
        moving = [s for s in segments if s["target_forward"] != 0]
        stopping = [s for s in segments if s["name"].startswith("stop")]
        turning = [s for s in segments if s["target_turn"] != 0]
        linear_stops = [s for s in stopping if s["name"].startswith(("stop_forward", "stop_backward"))]
        mean = lambda values: float(np.mean(values)) if values else None
        fail = sum(e["failure"] is not None for e in episodes)
        summary = {
            "survived": len(episodes) - fail, "episodes": len(episodes),
            "moving_forward_mae": mean([s["forward_mae"] for s in moving]),
            "stop_forward_mae": mean([s["forward_mae"] for s in stopping]),
            "stop_turn_mae": mean([s["turn_mae"] for s in stopping]),
            "turn_mae": mean([s["turn_mae"] for s in turning]),
            "moving_settle_mean_s": mean([s["forward_settle_s"] if s["forward_settle_s"] is not None else 4.0 for s in moving]),
            "stop_settle_mean_s": mean([s["forward_settle_s"] if s["forward_settle_s"] is not None else 4.0 for s in stopping]),
            "moving_settled_fraction": mean([s["forward_settle_s"] is not None for s in moving]),
            "stop_settled_fraction": mean([s["forward_settle_s"] is not None for s in stopping]),
            "linear_stop_settle_mean_s": mean([s["joint_settle_s"] if s["joint_settle_s"] is not None else 4.0 for s in linear_stops]),
            "linear_stop_settle_max_s": max([s["joint_settle_s"] if s["joint_settle_s"] is not None else 4.0 for s in linear_stops], default=None),
            "linear_stop_distance_mean_m": mean([s["distance_until_speed_settled_m"] for s in linear_stops if s["distance_until_speed_settled_m"] is not None]),
            "joint_settled_fraction": mean([s["joint_settle_s"] is not None for s in segments]),
            "body_contact_steps": sum(s["body_contact_steps"] for s in segments),
            "stationary_pitch_range_deg_max": max((s["parked_pitch_range_deg"] for s in segments if "parked_pitch_range_deg" in s), default=None),
            "stationary_drift_m_max": max((s["parked_max_displacement_m"] for s in segments if "parked_max_displacement_m" in s), default=None),
        }
        # 未收敛按 4 秒计分，失败优先惩罚；这个分数只选模型，不参与训练奖励。
        score = (
            1000.0 * fail + 30.0 * (summary["moving_forward_mae"] or 0)
            + 40.0 * (summary["stop_forward_mae"] or 0)
            + 2.0 * (summary["turn_mae"] or 0)
            + (summary["moving_settle_mean_s"] or 0) + 2 * (summary["linear_stop_settle_mean_s"] or 0)
            + 2 * (summary["stop_turn_mae"] or 0)
        )
        return {"protocol_version": 3, "summary": summary, "score": float(score), "episodes": episodes}, traces
    finally:
        for env in envs:
            env.close()
