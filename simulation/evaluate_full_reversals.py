"""Measure full-stick reversals with the board C policy and BMI088 quantization."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from balance_bot.continuous_recovery import ContinuousSupportPlant
from balance_bot.firmware_eval import firmware_factory
from evaluate_continuous_endurance import PROFILES


REVERSALS = 8
LEG_SECONDS = 2.8
START_SECONDS = 1.
RECOVERY_SECONDS = 4.


def episode(factory, profile, seed, with_turn, reversals):
    release = START_SECONDS + (reversals + 1) * LEG_SECONDS
    duration = release + RECOVERY_SECONDS
    env = factory(scene='flat', randomize_commands=False, uncertainty=PROFILES[profile],
                  max_episode_steps=round(duration / .002) + 1)
    try:
        env.reset(seed=seed, options=dict(command=(0., 0.), pitch=.05 if seed % 2 else -.05))
        phase = -2
        rows = []
        failure = None
        for step in range(round(duration / env.dt)):
            t = step * env.dt
            leg = int(np.floor((t - START_SECONDS + 1e-8) / LEG_SECONDS))
            if leg != phase:
                phase = leg
                forward = float((-1)**leg) if 0 <= leg <= reversals else 0.
                yaw = .35 * forward if with_turn else 0.
                env.set_command(forward, yaw)
            _, _, end, truncated, info = env.step(None)
            gyro = env.data.sensor('body_gyro').data
            rows.append([t, forward, yaw, info['forward_velocity'], info['yaw_rate'],
                         info['pitch'], info['roll'], info['tilt'], np.linalg.norm(gyro[:2]),
                         info['body_contact'], *env.data.qvel[env.wheel_dofs]])
            if end or truncated:
                failure = info.get('termination_reason')
                break
        trace = np.asarray(rows)
        complete = len(rows) == round(duration / env.dt) and failure is None
        legs = []
        for index in range(reversals + 1):
            end = START_SECONDS + (index + 1) * LEG_SECONDS
            steady = trace[(trace[:, 0] >= end - .5) & (trace[:, 0] < end - 1e-8)]
            if len(steady) == round(.5 / env.dt):
                legs.append(float(np.mean(steady[:, 1] * steady[:, 3])))
        tail = trace[trace[:, 0] >= release + 2.]
        pitch_range = float(np.rad2deg(np.ptp(tail[:, 5]))) if len(tail) else None
        neutral_speed = float(np.mean(abs(tail[:, 3]))) if len(tail) else None
        settled = bool(complete and pitch_range is not None and pitch_range < 1.
                       and neutral_speed < .025 and np.max(tail[:, 8]) < .2
                       and not np.any(tail[:, 9]))
        full_speed = len(legs) == reversals + 1 and min(legs) >= .90
        body_contact = float(trace[:, 9].sum() * env.dt)
        peak_yaw = float(np.max(abs(trace[:, 4])))
        peak_tilt = float(np.rad2deg(np.max(trace[:, 7])))
        result = dict(profile=profile, seed=seed, with_turn=with_turn, failure=failure,
                      elapsed_s=float(trace[-1, 0] + env.dt), full_speed=full_speed,
                      min_late_leg_speed_m_s=min(legs, default=None), settled=settled,
                      neutral_pitch_range_deg=pitch_range, neutral_speed_mae=neutral_speed,
                      max_tilt_deg=peak_tilt, max_abs_yaw_rad_s=peak_yaw, body_contact_s=body_contact,
                      max_wheel_rad_s=float(np.max(abs(trace[:, 10:12]))),
                      success=bool(complete and full_speed and settled and peak_tilt < 45.
                                   and peak_yaw < 4.5 and body_contact == 0.))
        return result, trace
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--firmware', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES,
                        default=['nominal', 'lag_gain', 'cogging', 'mixed', 'weak_motor', 'encoder_ripple_lag'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[57701, 57702])
    parser.add_argument('--reversals', type=int, default=REVERSALS)
    args = parser.parse_args()
    if args.reversals < 1:
        parser.error('--reversals must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.policy / 'run_config.json').read_text())

    def plant(**kwargs):
        return ContinuousSupportPlant(config=config['environment'], controller=config['controller'],
                                      bmi088_adc=True, **kwargs)

    factory = firmware_factory(args.firmware, plant, args.output / 'backend', full_car=True)
    rl = args.firmware / 'User/RL'
    report = dict(protocol='full_C_BMI088_full_stick_reversals', policy=str(args.policy),
                  firmware=str(args.firmware), profiles=args.profiles, seeds=args.seeds,
                  firmware_sha256={str(p.relative_to(args.firmware)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(rl.rglob('*')) if p.suffix in ('.h', '.c')},
                  reversals_per_episode=args.reversals, seconds_per_leg=LEG_SECONDS,
                  hardware_tested=False, episodes=[])
    for profile in args.profiles:
        for seed in args.seeds:
            for with_turn in (False, True):
                result, trace = episode(factory, profile, seed, with_turn, args.reversals)
                np.savez_compressed(args.output / f'{profile}_{seed}_{int(with_turn)}.npz', trace=trace)
                report['episodes'].append(result)
                report['summary'] = dict(passed=sum(e['success'] for e in report['episodes']),
                                         episodes=len(report['episodes']))
                pending = args.output / 'report.tmp'
                pending.write_text(json.dumps(report, indent=2) + '\n')
                pending.replace(args.output / 'report.json')
                print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
