"""v53 training-only terrain labels, temporal failure and recovery objectives.

The actor still receives exactly the deployed 460 IMU/encoder/history values.
Contact geometry, route and progress below are privileged training labels only.
"""
from copy import deepcopy
import mujoco
import numpy as np
from .proprio import ProprioDriveEnv
from .terrain_drive import ROUTES


RECOVERY_CONFIG = dict(pitch_deg=45., roll_deg=45., hard_deg=60.,
                       pitch_hold_s=.18, roll_hold_s=.08, recovering_hold_s=.30,
                       reset_deg=40., unsupported_body_s=.35,
                       recovery_s=1.5, stable_hold_s=.4)


class AttitudeFailure:
    """Same inertial decision as rl_attitude_guard.h; seconds, not frame counts."""
    def __init__(self, config=None):
        self.config = {**RECOVERY_CONFIG, **(config or {})}
        if set(self.config) != set(RECOVERY_CONFIG) or not all(np.isfinite(v) and v > 0 for v in self.config.values()):
            raise ValueError('Invalid recovery configuration')
        if not self.config['reset_deg'] < min(self.config['pitch_deg'], self.config['roll_deg']) < self.config['hard_deg']:
            raise ValueError('Invalid attitude hysteresis')
        self.pitch_s = self.roll_s = 0.

    def update(self, pitch, roll, tilt, gyro, dt):
        c = self.config
        if tilt >= np.deg2rad(c['hard_deg']):
            return True
        self.pitch_s = self.pitch_s + dt if abs(pitch) > np.deg2rad(c['pitch_deg']) else (0. if abs(pitch) < np.deg2rad(c['reset_deg']) else self.pitch_s)
        self.roll_s = self.roll_s + dt if abs(roll) > np.deg2rad(c['roll_deg']) else (0. if abs(roll) < np.deg2rad(c['reset_deg']) else self.roll_s)
        returning = pitch * gyro[1] < -.02
        pitch_hold = c['recovering_hold_s'] if returning else c['pitch_hold_s']
        return self.pitch_s + 1e-7 >= pitch_hold or self.roll_s + 1e-7 >= c['roll_hold_s']


class RecoveryDriveEnv(ProprioDriveEnv):
    def __init__(self, *, recovery=None, **kwargs):
        self.recovery_config = {**RECOVERY_CONFIG, **deepcopy(recovery or {})}
        self.failure_guard = AttitudeFailure(self.recovery_config)
        self._label_time = None
        self._labels = {}
        self._air_s = self._recovery_left = self._tail_s = self._unsupported_s = 0.
        self._was_grounded = True
        self._collision_left = 0.
        self.goal_hold = 0.
        self._goal_entered = None
        self.course = 'straight'
        super().__init__(**kwargs)
        self.fall_tilt_deg = self.recovery_config['hard_deg']
        # An actual rigid box, inactive unless configure_obstacle() is called.
        # terrain_step_1 exists in this scene; flat scenes remain obstacle-free.
        self._obstacle_id = None
        self._obstacle_original = None

    def configure_obstacle(self, height=.04, offset=0.):
        if self.scene != 'terrain' or not 0 < height <= .12:
            raise ValueError('Obstacle requires terrain scene and height in (0,.12]')
        geom = self.model.geom('terrain_step_1')
        if self._obstacle_original is None:
            self._obstacle_original = (geom.pos.copy(), geom.size.copy())
        self._obstacle_id = geom.id
        geom.pos[:] = [1., -5. + offset, height/2]
        geom.size[:] = [.06, .10, height/2]
        mujoco.mj_forward(self.model, self.data)

    def configure_steps(self, height):
        if not 0 < height <= .2:
            raise ValueError('Step height outside (0,.2]')
        for name, top in [('terrain_platform', 2*height), ('terrain_step_2', 2*height), ('terrain_step_1', height)]:
            geom = self.model.geom(name)
            geom.size[2] = top/2
            geom.pos[2] = top/2
        mujoco.mj_forward(self.model, self.data)

    def reset(self, **kwargs):
        self.failure_guard = AttitudeFailure(self.recovery_config)
        self._label_time = None
        self._labels = {}
        self._air_s = self._recovery_left = self._tail_s = self._unsupported_s = 0.
        self._was_grounded = True
        self._collision_left = 0.
        self.goal_hold = 0.
        self._goal_entered = None
        return super().reset(**kwargs)

    def _contact_labels(self, info):
        if self._label_time == self.data.time:
            return self._labels
        slope_touch = tail_touch = obstacle_touch = other_touch = False
        impulse = 0.
        rotation = self.data.xmat[self.chassis_id].reshape(3, 3)
        for index, contact in enumerate(self.data.contact):
            a, b = contact.geom1, contact.geom2
            static_a = self.model.geom_bodyid[a] == 0
            if static_a == (self.model.geom_bodyid[b] == 0):
                continue
            world, robot = (a, b) if static_a else (b, a)
            if robot in self._tyres:
                continue
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, world)
            local = rotation.T @ (contact.pos - self.data.xpos[self.chassis_id])
            slope = (name in ('terrain_access_ramp', 'terrain_drop_ramp')
                     or (name or '').startswith('continuous_ramp_')) and abs(contact.frame[2]) > .5
            tail = (self.route == 'stairs_down' and world != self._obstacle_id
                    and name in ('terrain_step_1', 'terrain_step_2', 'terrain_platform') and local[0] < -.025)
            slope_touch |= slope
            tail_touch |= tail
            obstacle_touch |= world == self._obstacle_id
            other_touch |= not (slope or tail or world == self._obstacle_id)
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, index, force)
            impulse += max(0., float(force[0])) * self.dt
        grounded = info['grounded']
        landed = grounded and not self._was_grounded and self._air_s >= .02
        if landed:
            self._recovery_left = self.recovery_config['recovery_s']
        self._air_s = 0. if grounded else self._air_s + self.dt
        self._was_grounded = grounded
        self._recovery_left = max(0., self._recovery_left - self.dt)
        self._collision_left = .8 if obstacle_touch else max(0.,self._collision_left-self.dt)
        self._tail_s = self._tail_s + self.dt if tail_touch else 0.
        unsupported = info['body_contact'] and not grounded and abs(info['vertical_velocity']) < .12
        self._unsupported_s = self._unsupported_s + self.dt if unsupported else 0.
        self._labels = dict(slope_contact=slope_touch, tail_contact=tail_touch,
                            obstacle_contact=obstacle_touch, other_contact=other_touch,
                            tail_contact_s=self._tail_s, body_impulse_ns=impulse,
                            landed=landed, recovering=self._recovery_left > 0.,
                            collision_recovery=self._collision_left > 0.,
                            unsupported_body_s=self._unsupported_s)
        self._label_time = float(self.data.time)
        return self._labels

    def _info(self):
        info = super()._info()
        info.update(self._contact_labels(info))
        return info

    def _has_fallen(self, info):
        gyro = self.data.sensor('body_gyro').data
        fallen = self.failure_guard.update(info['pitch'], info['roll'], info['tilt'], gyro, self.dt)
        info.update(pitch_limit_s=self.failure_guard.pitch_s, roll_limit_s=self.failure_guard.roll_s)
        # Flight alone is not a fall. A body resting unsupported is a failure.
        return bool(fallen or self.data.qpos[2] < .005 or info['unsupported_body_s'] >= self.recovery_config['unsupported_body_s'])

    def _reward(self, info, action, action_change):
        c = self.controller
        gyro = self.data.sensor('body_gyro').data
        # Penalise relative pitch on a supported slope; retain absolute roll.
        allowance = .5*min(abs(info['surface_slope']),np.deg2rad(20)) if info['grounded'] else 0.
        pitch_error = np.sign(info['pitch'])*max(0.,abs(info['pitch'])-allowance)
        speed_error = info['forward_velocity'] - c.filtered[0]
        yaw_error = info['yaw_rate'] - c.filtered[1]
        recovery = float(info['recovering'])
        reacting = info['collision_recovery']
        reward = (3. - (2. if reacting else 12.)*speed_error**2 - (.2 if reacting else 2.)*yaw_error**2
                  - (3.+5.*recovery)*pitch_error**2 - (6.+6.*recovery)*info['roll']**2
                  - (.08+.25*recovery)*float(np.square(gyro[:2]).sum())
                  - 2.*info['lateral_velocity']**2 - .015*np.square(action).sum()
                  - .02*np.square(action_change).sum())
        # No initial slope/tail-contact tax; penalise trapping through lost progress.
        reward -= 5.*info['obstacle_contact'] + 3.*info['other_contact']
        if info['tail_contact_s'] > .15 and c.requested[0] > .1:
            reward -= 4.*max(0., .7*c.filtered[0] - info['forward_velocity'])
        if info['recovering']:
            reward -= 2.*info['body_contact'] + min(2., info['body_impulse_ns']*5.)
        if abs(c.requested[0]) > .1 and info['grounded']:
            reward += 1.5*np.clip(info['forward_velocity']*np.sign(c.requested[0]), -.5, abs(c.requested[0]))
        if np.all(abs(c.requested) < 1e-6):
            reward -= 4.*abs(info['forward_velocity'])
            if c.hold_anchor is not None:
                reward -= 50.*abs(c.odometry - c.hold_anchor)
        # Physical-time integration avoids a 500Hz alive/contact reward imbalance.
        return float(reward*self.dt)

    def _termination_penalty(self, reason):
        return 8. if reason == 'fallen' else 2.

    def stable(self, info):
        gyro = self.data.sensor('body_gyro').data
        return bool(info['grounded'] and not info['body_contact']
                    and abs(info['pitch']) < np.deg2rad(12) and abs(info['roll']) < np.deg2rad(8)
                    and np.linalg.norm(gyro[:2]) < 1.
                    and abs(info['forward_velocity'] - self.controller.filtered[0]) < .15)

    def step(self, action):
        result = super().step(action)
        obs, reward, ended, truncated, info = result
        if self.route in ('uphill', 'stairs_down', 'jump', 'downhill') and not ended:
            from .terrain_benchmark import terrain_goal_reached
            passed = terrain_goal_reached(self, self.route)
            if passed and self._goal_entered is None:
                self._goal_entered=info['elapsed_seconds']
            self.goal_hold = self.goal_hold+self.dt if passed and self.stable(info) else 0.
            observed=(self.route not in ('stairs_down','jump') or
                      (self._goal_entered is not None and info['elapsed_seconds']-self._goal_entered>=1.5))
            if self.goal_hold >= self.recovery_config['stable_hold_s'] and observed:
                truncated = True
                info.update(termination_reason='route_complete', is_success=True)
                reward += 2.
        info['stable_goal_s'] = self.goal_hold
        return obs, reward, ended, truncated, info
