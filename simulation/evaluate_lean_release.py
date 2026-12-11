"""Replay a manually supported pitch release in the full firmware C loop."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from balance_bot.continuous_recovery import ContinuousSupportPlant
from balance_bot.firmware_eval import firmware_factory
from evaluate_impulse import PROFILES


def release(factory, profile, seed, pitch_deg, command, lean_seconds):
    env = factory(scene='flat', randomize_commands=False, uncertainty=PROFILES[profile],
                  max_episode_steps=2601)
    try:
        env.reset(seed=seed, options=dict(command=(command, 0.), pitch=0.))
        start_tick = 600
        lean_ticks = round(lean_seconds/env.dt)
        release_tick = start_tick + lean_ticks
        trace = []
        failure = None
        for tick in range(2500):
            if start_tick <= tick <= release_tick:
                rotation = env.data.xmat[env.chassis_id].reshape(3, 3)
                yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                qyaw = np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)])
                phase = np.pi * (tick-start_tick)/lean_ticks if lean_ticks else np.pi
                pitch = np.deg2rad(pitch_deg) * .5*(1.-np.cos(phase))
                pitch_rate = np.deg2rad(pitch_deg) * .5*np.pi*np.sin(phase)/lean_seconds if lean_ticks else 0.
                half_pitch = pitch/2
                qpitch = np.array([np.cos(half_pitch), 0., np.sin(half_pitch), 0.])
                mujoco.mju_mulQuat(env.data.qpos[3:7], qyaw, qpitch)
                env.data.qvel[3:6] = 0.
                env.data.qvel[4] = pitch_rate
                mujoco.mj_forward(env.model, env.data)
            _, _, ended, truncated, info = env.step(None)
            debug = env.deployment_debug()
            trace.append([tick*env.dt, info['pitch'], info['roll'], info['tilt'],
                          info['forward_velocity'], info['yaw_rate'], info['body_contact'],
                          *env.data.qvel[env.wheel_dofs], *debug])
            if ended or truncated:
                failure = info.get('termination_reason')
                break
        values = np.asarray(trace)
        data = values[release_tick:]
        currents = values[:, 16:18] * (.12/.015622389307)
        # The fault zeros both outputs immediately. That required falling edge
        # is excluded from the measure of current jumps during active inference.
        through = len(values) - int(failure is not None)
        active = currents[max(0, start_tick-1):through]
        jump = float(np.max(abs(np.diff(active, axis=0)), initial=0.))
        tail = data[-250:]
        success = bool(failure is None and len(tail)==250 and
                       np.max(tail[:, 3]) < np.deg2rad(6.) and
                       np.mean(abs(tail[:, 4]-command)) < .06 and not np.any(tail[:, 6]))
        result = dict(profile=profile, seed=seed, pitch_deg=pitch_deg, command=command,
                      failure=failure, success=success, max_current_jump_a=jump,
                      max_tilt_deg=float(np.rad2deg(np.max(values[:, 3]))),
                      max_wheel_rad_s=float(np.max(abs(values[:, 7:9]))),
                      peak_yaw_rad_s=float(np.max(abs(values[:, 5]))),
                      body_contact_s=float(values[:, 6].sum()*env.dt))
        return result, values
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--firmware', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES,
                        default=['nominal', 'lag_gain', 'cogging', 'mixed'])
    parser.add_argument('--seed', type=int, default=58101)
    parser.add_argument('--angles', type=float, nargs='+', default=[14., 20., 26., 32.])
    parser.add_argument('--lean-seconds', type=float, default=0.)
    args = parser.parse_args()
    if not 0 <= args.lean_seconds <= 1.:
        parser.error('--lean-seconds must be in [0, 1]')
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.policy / 'run_config.json').read_text())

    def plant(**kwargs):
        return ContinuousSupportPlant(config=config['environment'], controller=config['controller'],
                                      bmi088_adc=True, **kwargs)

    factory = firmware_factory(args.firmware, plant, args.output/'backend', full_car=True)
    episodes = []
    for profile in args.profiles:
        for command in (0., .55):
            for angle in args.angles:
                for sign in (-1., 1.):
                    result, data = release(factory, profile, args.seed, sign*angle, command, args.lean_seconds)
                    name = f'{profile}_{command:g}_{sign*angle:g}'
                    np.savez_compressed(args.output/f'{name}.npz', trace=data)
                    episodes.append(result)
                    print(json.dumps(result), flush=True)
    (args.output/'report.json').write_text(json.dumps(dict(hardware_tested=False, lean_seconds=args.lean_seconds, episodes=episodes,
        summary=dict(passed=sum(e['success'] for e in episodes), episodes=len(episodes))), indent=2)+'\n')


if __name__ == '__main__':
    main()
