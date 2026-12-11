"""Counterexamples for reward-only route guidance; no change to actor inputs."""
import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from balance_bot.continuous_recovery import ContinuousSupportPlant, ContinuousTerrainCurriculum, MODEL
from balance_bot.ridge_geometry import make_ridge_model


class Tests(unittest.TestCase):
    def setUp(self):
        config = Path(__file__).resolve().parent / 'policies/v59b/run_config.json'
        self.meta = json.loads(config.read_text())
        self.envs=[]

    def tearDown(self):
        for env in self.envs:env.close()

    def env(self,enabled=True,route='flat'):
        env=ContinuousSupportPlant(config=self.meta['environment'],controller=self.meta['controller'],
            model_path=MODEL,route=route,randomize_commands=False,route_progress_reward=enabled)
        self.envs.append(env);env.course='bumps' if route=='flat' else route
        env.reset(seed=58000,options=dict(command=(.6,0.),pitch=0.))
        env.controller.requested[:]=[.6,0.];env.controller.filtered[:]=[.6,0.]
        env.data.qvel[:]=0.;env.force_schedule=[]
        return env

    def reward(self,env,**updates):
        info=dict(surface_slope=0.,pitch=0.,roll=0.,forward_velocity=.6,yaw_rate=0.,tilt=0.,
                  grounded=True,body_contact=False,lateral_velocity=0.)
        info.update(updates)
        return env._reward(info,np.zeros(2),np.zeros(2))

    def test_disabled_contract_and_actor_observation_identical(self):
        a,b=self.env(False),self.env(True)
        np.testing.assert_array_equal(a._observation(),b._observation())
        # Reward guidance is inactive on ordinary flat motion and wall recovery.
        for course in ['hold','straight','combo','turn','wall']:
            a.course=b.course=course
            self.assertEqual(self.reward(a),self.reward(b))
        self.assertEqual(a.observation_space.shape,(460,))

    def test_driving_away_after_a_spin_is_not_course_progress(self):
        forward,escaped=self.env(),self.env()
        forward.data.qvel[:2]=.6*forward.route_axis
        escaped.data.qvel[:2]=-.6*escaped.route_axis
        # Identical body-speed reward inputs; only actual route direction differs.
        self.assertGreater(self.reward(forward),self.reward(escaped)+.003)

    def test_descent_world_negative_velocity_counts_as_forward(self):
        env=self.env(route='stairs_down')
        self.assertLess(env.route_axis[0],-.99)
        env.data.qvel[:2]=.6*env.route_axis
        good=self.reward(env)
        env.quiet_s=0.;env.data.qvel[:2]=-.6*env.route_axis
        self.assertGreater(good,self.reward(env)+.003)

    def test_lane_escape_loses_reward_without_terminating(self):
        a,b=self.env(),self.env()
        a.data.qvel[:2]=b.data.qvel[:2]=[.6,0.]
        b.data.qpos[1]+=2.
        self.assertGreater(self.reward(a),self.reward(b)+.005)
        b.wheel_contacts=lambda:[True,False]
        self.assertFalse(b._has_fallen(dict(tilt=2.,body_contact=True)))

    def test_intentional_yaw_uses_integrated_reference(self):
        env=self.env();env.controller.filtered[1]=.2
        yaw=env.route_heading+.2*env.dt
        env.data.qpos[3:7]=[np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        mujoco.mj_forward(env.model,env.data)
        self.reward(env,yaw_rate=.2)
        self.assertAlmostEqual(env.episode_metrics['route_heading_error_rad'],0.,places=10)

    def test_arrival_only_pays_after_quiet_touchdown(self):
        env=self.env();env.data.qpos[:3]=[5.3,env.route_origin[1],.03]
        env.data.qvel[:2]=[.6,0.]
        env.quiet_s=.498
        quiet=self.reward(env)
        self.assertTrue(env.episode_metrics['route_stable_arrival'])
        env.quiet_s=.498
        collision=self.reward(env,body_contact=True)
        self.assertFalse(env.episode_metrics['route_stable_arrival'])
        self.assertGreater(quiet,collision+.01)
        env.quiet_s=.498
        self.reward(env,grounded=False)
        self.assertFalse(env.episode_metrics['route_stable_arrival'])

    def test_ridge_credit_requires_clearance_and_consecutive_support(self):
        env = self.env()
        env.ridge_progress_reward = True
        env.ridge_edges = np.array([.635])
        env.data.qpos[:3] = [.7, -15., .03]
        mujoco.mj_forward(env.model, env.data)
        info = dict(body_contact=False, tilt=0., forward_velocity=.6)
        env.wheel_support = [True, False]
        for _ in range(60):
            self.assertEqual(env._ridge_credit(info, np.zeros(3)), 0.)
        env.wheel_support = [True, True]
        for _ in range(49):
            self.assertEqual(env._ridge_credit(info, np.zeros(3)), 0.)
        info['body_contact'] = True
        self.assertEqual(env._ridge_credit(info, np.zeros(3)), 0.)
        info['body_contact'] = False
        for _ in range(49):
            self.assertEqual(env._ridge_credit(info, np.zeros(3)), 0.)
        self.assertEqual(env._ridge_credit(info, np.zeros(3)), 2.)
        self.assertEqual(env._ridge_credit(info, np.zeros(3)), 0.)

    def test_high_lessons_keep_short_and_full_terrain_at_stage_zero(self):
        env = ContinuousTerrainCurriculum(config=self.meta['environment'], controller=self.meta['controller'],
                                         contact_focus=True, ridge_curriculum=True)
        self.envs.append(env)
        counts = {}
        for seed in range(58100, 58200):
            obs, _ = env.reset(seed=seed)
            if env.rough_lesson in ('short_high_ridges', 'full_high_ridges'):
                counts[env.rough_lesson] = len(env.ridge_edges)
                self.assertGreaterEqual(2 * env.model.geom('continuous_bump_0').size[2], .015)
                self.assertEqual(obs.shape, (460,))
        self.assertEqual(counts, {'short_high_ridges': 3, 'full_high_ridges': 12})

    def test_single_ridge_practice_uses_time_limit_and_restores_full_courses(self):
        env = ContinuousTerrainCurriculum(config=self.meta['environment'], controller=self.meta['controller'],
                                         contact_focus=True, ridge_curriculum=True, single_ridge_practice=True)
        self.envs.append(env)
        single = set()
        ordinary = False
        for seed in range(58100, 58300):
            obs, _ = env.reset(seed=seed)
            if env.rough_lesson != 'single_square_ridge':
                self.assertEqual(env.max_episode_steps, env.normal_episode_steps)
                ordinary |= len(env.ridge_edges) == 12
                continue
            self.assertEqual(obs.shape, (460,))
            self.assertEqual(len(env.ridge_edges), 1)
            self.assertAlmostEqual(env.max_episode_steps * env.dt, 9.)
            g = env.model.geom('continuous_bump_0')
            self.assertAlmostEqual(2*g.size[2], env.single_ridge_height_m)
            single.add('high' if env.single_ridge_height_m >= .017 else 'low')
            env._steps = env.max_episode_steps - 1
            _, _, terminated, truncated, info = env.step(np.zeros(2))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(info['rough_lesson'], 'single_square_ridge')
        self.assertTrue(ordinary)
        self.assertEqual(single, {'low', 'high'})

    def test_supported_recovery_cost_cannot_make_immediate_termination_cheaper(self):
        legacy, bounded = self.env(), self.env()
        bounded.bounded_recovery_cost = True
        self.assertEqual(self.reward(legacy), self.reward(bounded))
        bounded.data.qvel[bounded.wheel_dofs] = 1000.
        bounded.wheel_contacts = lambda: [True, False]
        self.assertFalse(bounded._has_fallen(dict(tilt=2.9)))
        reward = self.reward(bounded, tilt=2.9, body_contact=True)
        self.assertGreater(reward / (1. - .9997), -bounded._termination_penalty('fallen'))

    def test_bevel_lessons_have_wheel_contacts_and_restore_square_terrain(self):
        with tempfile.TemporaryDirectory() as temp:
            model = make_ridge_model(Path(temp))
            env = ContinuousTerrainCurriculum(config=self.meta['environment'], controller=self.meta['controller'],
                                             model_path=model, contact_focus=True, ridge_curriculum=True,
                                             ridge_edge_curriculum=True)
            self.envs.append(env)
            seen = set()
            for seed in range(58100, 58500):
                obs, _ = env.reset(seed=seed)
                edge = env.ridge_edge_mm
                active = {bevel for bevel in (12, 24)
                          if env.model.geom(f'lesson_bump_{bevel}_0').contype[0]}
                self.assertEqual(active, {edge} if edge else set())
                square = env.model.geom('continuous_bump_0')
                self.assertEqual(bool(square.contype[0]), not edge)
                if not edge or edge in seen:
                    continue
                geom = env.model.geom(f'lesson_bump_{edge}_0')
                self.assertEqual(obs.shape, (460,))
                self.assertAlmostEqual(env.ridge_edges[0], geom.pos[0] + .035)
                env.data.qpos[:3] = [geom.pos[0], geom.pos[1], .047]
                env.data.qpos[3:7] = [1., 0., 0., 0.]
                mujoco.mj_forward(env.model, env.data)
                pairs = [{c.geom1, c.geom2} for c in env.data.contact]
                self.assertTrue(all({geom.id, tyre} in pairs for tyre in env._tyres))
                seen.add(edge)
            self.assertEqual(seen, {12, 24})

    def test_terrain_stop_is_not_credited_as_requested_rest(self):
        env = self.env()
        env.outer[:] = [.6, 0.]
        env.supervisor.hold = True
        env.controller.requested[:]=[0., 0.]
        env.controller.filtered[:]=[0., 0.]
        env.data.sensor('body_gyro').data[:] = 0.
        env.quiet_s = .998
        legacy = self.reward(env, forward_velocity=0.)
        self.assertAlmostEqual(legacy / env.dt, 10.5)
        observation = env._observation().copy()
        env.terrain_intent_reward = True
        corrected = self.reward(env, forward_velocity=0.)
        self.assertAlmostEqual(corrected / env.dt, -3.75)
        self.assertEqual(env.quiet_s, 0.)
        self.assertAlmostEqual(env.terrain_veto_s, env.dt)
        self.assertFalse(env._has_fallen(dict(tilt=0., body_contact=False)))
        np.testing.assert_array_equal(env._observation(), observation)

    def test_wall_backoff_and_operator_neutral_keep_original_reward(self):
        env = self.env()
        env.supervisor.hold = True
        env.controller.requested[:] = [-.15, 0.]
        env.controller.filtered[:] = [-.15, 0.]
        for course, forward in [('wall', .6), ('stairs_down', 0.)]:
            env.course = course
            env.outer[:] = [forward, 0.]
            env.terrain_intent_reward = False
            env.quiet_s = 0.
            legacy = self.reward(env, forward_velocity=-.12)
            env.terrain_intent_reward = True
            env.quiet_s = 0.
            self.assertEqual(self.reward(env, forward_velocity=-.12), legacy)
            self.assertEqual(env.terrain_veto_s, 0.)


if __name__=='__main__':unittest.main()
