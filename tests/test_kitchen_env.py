from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import unittest
from unittest import mock

import gym
import numpy as np
from omegaconf import OmegaConf

from zprl.env.kitchen.kitchen_image_wrapper import (
    KitchenEarlyStopWrapper, KitchenImageWrapper, kitchen_action_space, resolve_render_device_id)
from zprl.gym_util.multistep_wrapper import MultiStepWrapper


class FakeKitchen(gym.Env):
    def __init__(self, solved, max_steps=75):
        self.solved = solved
        self.max_steps = max_steps

    def reset(self):
        self.index = 0
        return np.zeros(9, dtype=np.float32)

    def step(self, action):
        self.last_action = action
        solved = self.solved[self.index]
        self.index += 1
        info = dict(solved=solved)
        done = self.index == self.max_steps
        if done:
            info['TimeLimit.truncated'] = True
        return np.zeros(9, dtype=np.float32), -999., done, info


def make_fake_wrapper(solved, threshold=6, max_steps=75):
    env = KitchenImageWrapper.__new__(KitchenImageWrapper)
    env.env = FakeKitchen(solved, max_steps)
    env.success_required_steps = threshold
    env.track_task_completion = False
    env.action_space = kitchen_action_space()
    env.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(9,), dtype=np.float32)
    env.get_observation = lambda obs: obs

    def reset(**kwargs):
        env.task_id = kwargs.get('task_id', 0)
        env.solved_steps = env.elapsed_steps = 0
        env.episode_success = False
        return env.env.reset()

    env.reset = reset
    env.reset()
    return env


class KitchenWrapperTest(unittest.TestCase):
    def test_device_mapping_parameter_env_and_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_render_device_id(), 1)
            self.assertEqual(resolve_render_device_id(1), 0)
            os.environ['CUDA_VISIBLE_DEVICES'] = '2,0'
            for device_id, egl_id in [(0, 1), (1, 0), (2, 2), (3, 3)]:
                os.environ['MUJOCO_EGL_DEVICE_ID'] = str(device_id)
                self.assertEqual(resolve_render_device_id(), egl_id)
                self.assertEqual(resolve_render_device_id(None), egl_id)
                self.assertEqual(resolve_render_device_id(0), 1)
                self.assertEqual(resolve_render_device_id(1), 0)

    def test_cumulative_threshold_and_latched_reward(self):
        env = make_fake_wrapper([True, False, True, True, False, True, True, True, False])
        rewards = []
        for i in range(9):
            _, reward, done, info = env.step(np.ones(9) * 3)
            rewards.append(reward)
            self.assertFalse(done)
            self.assertEqual(info['task_reward'], reward)
            self.assertEqual(info['episode_success'], reward == 1)
            np.testing.assert_array_equal(env.env.last_action, np.full(9, 3.))
        self.assertEqual(rewards, [0] * 7 + [1, 1])
        self.assertEqual(info['solved_steps'], 6)
        self.assertFalse(info['solved'])
        env.reset()
        self.assertEqual(env.solved_steps, 0)
        self.assertFalse(env.episode_success)

    def test_absolute_targets_and_invalid_actions(self):
        env = make_fake_wrapper([False] * 3)
        target = np.array([2., -1.5, 1.2, -2.5, 0., 1.7, -.3, .02, .03], dtype=np.float32)
        env.step(target)
        np.testing.assert_array_equal(env.env.last_action, target.astype(np.float64))
        self.assertEqual(env.env.last_action.dtype, np.float64)
        for action in [np.zeros(8), np.full(9, np.nan), np.full(9, np.inf)]:
            with self.assertRaises(ValueError):
                env.step(action)

    def test_configurable_threshold(self):
        for threshold in (1, 3, 6):
            env = make_fake_wrapper([True] * 8, threshold=threshold)
            rewards = [env.step(np.zeros(9))[1] for _ in range(8)]
            self.assertEqual(rewards, [0] * (threshold - 1) + [1] * (9 - threshold))

    def test_early_stop_inside_chunk_and_timeout_precedence(self):
        for limit in (3, 75):
            base = make_fake_wrapper([True] * 8, threshold=3, max_steps=limit)
            early = KitchenEarlyStopWrapper(base)
            env = MultiStepWrapper(early, n_obs_steps=2, n_action_steps=8)
            env.reset(task_id=4, seed=20)
            obs, reward, done, info = env.step(np.zeros((8, 9)))
            self.assertTrue(done)
            self.assertEqual(reward, 1)
            self.assertEqual(info['executed_action_steps'], 3)
            self.assertEqual(info['raw_reward'], 1)
            self.assertFalse(info.get('TimeLimit.truncated', False))
            self.assertEqual(info['task_id'][-1], 4)
            self.assertTrue(info['episode_success'][-1])
            self.assertEqual(obs.shape, (2, 9))
            env.reset(task_id=1)
            self.assertEqual(base.solved_steps, 0)

    def test_timeout_chunk_preserves_terminal_observation(self):
        for use_early_stop in (False, True):
            base = make_fake_wrapper([False] * 10, max_steps=10)
            inner = KitchenEarlyStopWrapper(base) if use_early_stop else base
            env = MultiStepWrapper(inner, n_obs_steps=2, n_action_steps=8)
            env.reset()
            self.assertFalse(env.step(np.zeros((8, 9)))[2])
            obs, reward, done, info = env.step(np.zeros((8, 9)))
            self.assertTrue(done)
            self.assertTrue(info['TimeLimit.truncated'])
            self.assertEqual(info['executed_action_steps'], 2)
            self.assertEqual(reward, 0)
            np.testing.assert_array_equal(info['terminal_observation'], obs)


def kitchen_kwargs(**overrides):
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / 'zprl/config/task/kitchen_image.yaml')
    kwargs = dict(shape_meta=cfg.shape_meta, tasks=cfg.tasks,
                  dataset_root=str(Path(__file__).resolve().parents[1] / cfg.dataset_root),
                  seed=42)
    kwargs.update(overrides)
    return kwargs


def kitchen_rollout_worker(seed, ready=None):
    """Spawn-safe integration probe, also usable for the 20-worker smoke test."""
    import subprocess
    import xml.etree.ElementTree as ET
    env = KitchenImageWrapper(**kitchen_kwargs(seed=seed))
    digest = hashlib.sha256()
    state_digest = hashlib.sha256()
    image_digests = []
    try:
        if ready is not None:
            ready.wait(timeout=120)
        for task_id in range(5):
            obs = env.reset(task_id=task_id, seed=seed)
            for value in obs.values():
                digest.update(value.tobytes())
            state_digest.update(env.env.unwrapped.sim.data.qpos.tobytes())
            state_digest.update(env.env.unwrapped.sim.model.body_pos.tobytes())
            image_digests.append(hashlib.sha256(obs['image'].tobytes()).hexdigest())
            for _ in range(3):
                obs, reward, done, info = env.step(np.full(9, 0.1))
                assert not done and reward in (0, 1)
                assert all(np.isfinite(value).all() for value in obs.values())
                digest.update(obs['robot_qpos'].tobytes())
                state_digest.update(env.env.unwrapped.sim.data.qpos.tobytes())
        root = ET.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x']))
        gpu_uuids = [gpu.findtext('uuid') for gpu in root.findall('gpu')
                     if any(proc.findtext('pid') == str(os.getpid())
                            for proc in gpu.findall('./processes/process_info'))]
        return dict(seed=seed, digest=digest.hexdigest(), pid=os.getpid(),
                    state_digest=state_digest.hexdigest(), image_digests=image_digests,
                    egl_device_id=env.egl_device_id, gpu_uuids=gpu_uuids)
    finally:
        env.close()


@unittest.skipUnless(os.environ.get('KITCHEN_ENV_TESTS') == '1',
                     'Activate kitchen and set KITCHEN_ENV_TESTS=1 for real EGL tests')
class KitchenEnvIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.env = KitchenImageWrapper(**kitchen_kwargs())

    def tearDown(self):
        self.env.close()
        self.env.close()

    def test_independent_task_completion_and_reset(self):
        env = self.env
        env.track_task_completion = True
        env.reset(task_id=0, seed=40)
        native = env.env.unwrapped
        for _ in range(env.success_required_steps):
            for task_id in (1, 2):
                indices = env.task_goal_indices[task_id]
                native.sim.data.qpos[native.obj['dof_adrs'][indices]] = (
                    env.task_templates[task_id]['goal'][indices])
            native.sim.data.qvel[:] = 0
            native.sim.forward()
            _, _, _, info = env.step(np.zeros(9))
        np.testing.assert_array_equal(
            info['task_solved_steps'] >= env.success_required_steps,
            [False, True, True, False, False])
        self.assertFalse(info['episode_success'])
        saved = info['task_solved_steps'].copy()
        env.reset(task_id=1, seed=40)
        np.testing.assert_array_equal(env.task_solved_steps, np.zeros(5))
        np.testing.assert_array_equal(info['task_solved_steps'], saved)

    def test_native_task_templates_and_five_task_timeout(self):
        env = self.env
        sim_id = id(env.env.unwrapped.sim)
        for task_id, name in env.task_names.items():
            original = gym.make(name)
            try:
                template = env.task_templates[task_id]
                for key in ('goal', 'init_qpos', 'init_qvel', 'interact_sid'):
                    np.testing.assert_array_equal(template[key], getattr(original.unwrapped, key))
            finally:
                original.close()
            obs = env.reset(task_id=task_id, seed=10)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(obs['lang_emb'].shape, (512,))
            np.testing.assert_array_equal(obs['lang_emb'], env.language_embeddings[task_id])
            np.testing.assert_array_equal(obs['robot_qpos'],
                                          env.env.unwrapped.sim.data.qpos[:9].astype(np.float32))
            np.testing.assert_array_equal(env.render(),
                                          (obs['image'].transpose(1, 2, 0) * 255).astype(np.uint8))
            self.assertGreater(env.render().std(), 1)
            self.assertEqual(id(env.env.unwrapped.sim), sim_id)
            for step in range(75):
                _, reward, done, info = env.step(np.zeros(9))
                self.assertEqual(done, step == 74)
                self.assertIn(reward, (0., 1.))
            self.assertTrue(info['TimeLimit.truncated'])
            self.assertEqual(gym.spec(name).max_episode_steps, 50)

    def test_task_switch_and_reseed_task_selection(self):
        from mj_envs.envs.relay_kitchen.kitchen_multitask_v2 import KitchenFrankaRandomDesk
        env = self.env
        native = env.env.unwrapped
        self.assertIs(type(native), KitchenFrankaRandomDesk)
        for task_id in range(5):
            env.reset(task_id=task_id, seed=123)
            for _ in range(3):
                env.step(np.linspace(-0.5, 0.5, 9))
            next_id = (task_id + 1) % 5
            obs = env.reset(task_id=next_id)
            template = env.task_templates[next_id]
            np.testing.assert_array_equal(native.goal, template['goal'])
            np.testing.assert_array_equal(native.init_qpos, template['init_qpos'])
            self.assertEqual(native.interact_sid, template['interact_sid'])
            np.testing.assert_array_equal(obs['lang_emb'], env.language_embeddings[next_id])
            self.assertEqual(env.solved_steps, 0)
        env.reset(seed=321)
        task_id = env.task_id
        env.reset()
        env.reset(seed=321)
        self.assertEqual(env.task_id, task_id)

    def test_active_task_resets_keep_full_language_cache(self):
        self.env.close()
        self.env = KitchenImageWrapper(**kitchen_kwargs(task_ids=[1, 3]))
        self.assertEqual(len(self.env.language_embeddings), 5)
        selected = set()
        for _ in range(12):
            obs = self.env.reset()
            selected.add(self.env.task_id)
            np.testing.assert_array_equal(obs['lang_emb'],
                                          self.env.language_embeddings[self.env.task_id])
        self.assertEqual(selected, {1, 3})
        with self.assertRaisesRegex(ValueError, 'active tasks'):
            self.env.reset(task_id=0)

    def test_reset_sequence_and_global_rng_isolation(self):
        np.random.seed(41)
        expected = np.random.random(10)
        np.random.seed(41)
        sequences = []
        for _ in range(2):
            self.env.close()
            self.env = KitchenImageWrapper(**kitchen_kwargs(seed=7))
            env = self.env
            sequence = []
            for _ in range(4):
                obs = env.reset()
                sequence.append((env.task_id, env.env.unwrapped.sim.model.body_pos.copy(),
                                 obs['robot_qpos'].copy()))
                env.step(np.zeros(9))
            sequences.append(sequence)
        np.testing.assert_array_equal(np.random.random(10), expected)
        for first, second in zip(*sequences):
            for left, right in zip(first, second):
                np.testing.assert_array_equal(left, right)
        self.assertFalse(np.array_equal(sequences[0][0][1], sequences[0][1][1]))

    def test_physical_goal_success_and_early_stop(self):
        env = KitchenEarlyStopWrapper(self.env)
        native = self.env.env.unwrapped
        for task_id in range(5):
            env.reset(task_id=task_id, seed=40)
            for step in range(1, self.env.success_required_steps + 1):
                # Exercise the actual native solved predicate, without requiring
                # a trained policy to discover the goal during this test.
                native.sim.data.qpos[native.obj['dof_adrs']] = native.goal
                native.sim.data.qvel[:] = 0
                native.sim.forward()
                _, reward, done, info = env.step(np.zeros(9))
                self.assertTrue(info['solved'])
                self.assertEqual(reward, float(step == self.env.success_required_steps))
                self.assertEqual(done, step == self.env.success_required_steps)
            self.assertFalse(info['TimeLimit.truncated'])

    def test_custom_limit_with_multistep(self):
        self.env.close()
        self.env = KitchenImageWrapper(**kitchen_kwargs(max_steps=11, success_required_steps=1))
        env = MultiStepWrapper(self.env, n_obs_steps=2, n_action_steps=8)
        env.reset(task_id=3, seed=1)
        self.assertFalse(env.step(np.zeros((8, 9)))[2])
        obs, _, done, info = env.step(np.zeros((8, 9)))
        self.assertTrue(done)
        self.assertEqual(info['executed_action_steps'], 3)
        self.assertTrue(info['TimeLimit.truncated'])
        for key in obs:
            np.testing.assert_array_equal(info['terminal_observation'][key], obs[key])

    def test_spawn_reproducibility(self):
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
            results = list(pool.map(kitchen_rollout_worker, [123, 123]))
        self.assertEqual(len({result['pid'] for result in results}), 2)
        self.assertEqual(results[0]['state_digest'], results[1]['state_digest'])
        self.assertEqual(results[0]['gpu_uuids'], results[1]['gpu_uuids'])


if __name__ == '__main__':
    unittest.main()
