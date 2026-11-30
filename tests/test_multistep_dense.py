import unittest

import gym
import numpy as np

from zprl.env.kitchen.kitchen_image_wrapper import KitchenEarlyStopWrapper
from zprl.gym_util.async_vector_env import AsyncVectorEnv
from zprl.gym_util.multistep_wrapper import MultiStepWrapper


class CounterEnv(gym.Env):
    """Expose a reused frame buffer and distinct env/task rewards."""
    def __init__(self, timeout, success=None):
        self.timeout = timeout
        self.success = success
        self.action_space = gym.spaces.Box(-10, 10, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({'state': self.action_space})
        self.state = np.zeros(1, dtype=np.float32)

    def reset(self):
        self.state[:] = 0
        return {'state': self.state}

    def step(self, action):
        self.state += 1
        timeout = self.state.item() == self.timeout
        success = self.state.item() == self.success
        info = {'episode_success': success, 'task_reward': float(success),
                'TimeLimit.truncated': timeout}
        return {'state': self.state}, -1., timeout, info


def make_env(timeout, success=None, max_steps=None, return_dense=True):
    env = KitchenEarlyStopWrapper(CounterEnv(timeout, success))
    return MultiStepWrapper(env, n_obs_steps=1, n_action_steps=3,
                            max_episode_steps=max_steps, reward_offset=5., return_dense=return_dense)


class DenseChunkTest(unittest.TestCase):
    def test_partial_chunks_and_async_reset(self):
        env = AsyncVectorEnv([lambda: make_env(2, success=2), lambda: make_env(9, max_steps=4)],
                             context='spawn')
        self.addCleanup(env.close)
        action = np.arange(6, dtype=np.float32).reshape(2, 3, 1)
        env.reset()
        obs, rewards, dones, infos = env.step(action)
        np.testing.assert_array_equal(obs['state'].ravel(), [0, 3])
        np.testing.assert_array_equal(rewards, [4, 4])
        np.testing.assert_array_equal(dones, [True, False])
        first, other = [info['dense'] for info in infos]
        self.assertEqual(infos[0]['executed_action_steps'], 2)
        np.testing.assert_array_equal(first['actions'], action[0, :2])
        np.testing.assert_array_equal(first['next_obs']['state'].ravel(), [1, 2])
        np.testing.assert_array_equal(first['rewards'], [0, 1])
        np.testing.assert_array_equal(first['terminated'], [False, True])
        self.assertFalse(first['truncated'].any())
        self.assertEqual(infos[1]['executed_action_steps'], 3)
        np.testing.assert_array_equal(other['next_obs']['state'].ravel(), [1, 2, 3])
        self.assertFalse(other['terminated'].any() or other['truncated'].any())

        obs, _, _, infos = env.step(action)
        last = infos[1]['dense']
        np.testing.assert_array_equal(last['actions'], action[1, :1])
        np.testing.assert_array_equal(last['next_obs']['state'].ravel(), [4])
        np.testing.assert_array_equal(last['terminated'], [False])
        np.testing.assert_array_equal(last['truncated'], [True])
        np.testing.assert_array_equal(obs['state'][1].ravel(), [0])

    def test_native_timeout_and_opt_in(self):
        action = np.ones((3, 1), dtype=np.float32)
        for enabled in (False, True):
            env = make_env(timeout=2, return_dense=enabled)
            self.addCleanup(env.close)
            env.reset()
            _, _, _, info = env.step(action)
            self.assertEqual(enabled, 'dense' in info)
            if enabled:
                dense = info['dense']
                np.testing.assert_array_equal(dense['truncated'], [False, True])
                self.assertFalse(dense['terminated'].any())
                action.fill(5)
                np.testing.assert_array_equal(dense['actions'].ravel(), [1, 1])

