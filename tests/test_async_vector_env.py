import unittest

import gym
import numpy as np

from zprl.gym_util.async_vector_env import AsyncVectorEnv


class CounterEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32)})
        self.action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
        self.value = 0.

    def set_value(self, value):
        self.value = value

    def reset(self):
        return {'state': np.array([self.value], dtype=np.float32)}

    def step(self, action):
        self.value += float(action[0])
        return self.reset(), self.value, False, {'value': self.value}


class AsyncVectorEnvTest(unittest.TestCase):
    def test_spawn_shared_memory_and_pipe_observations(self):
        for shared_memory in (True, False):
            with self.subTest(shared_memory=shared_memory):
                env = AsyncVectorEnv([CounterEnv] * 2, shared_memory=shared_memory,
                                     context='spawn')
                try:
                    env.call_each('set_value', kwargs_list=[{'value': 2.}, {'value': 5.}])
                    np.testing.assert_array_equal(env.reset()['state'], [[2.], [5.]])
                    obs, reward, done, info = env.step(np.array([[0.5], [-0.5]]))
                    np.testing.assert_array_equal(obs['state'], [[2.5], [4.5]])
                    np.testing.assert_array_equal(reward, [2.5, 4.5])
                    self.assertFalse(done.any())
                    self.assertEqual([item['value'] for item in info], [2.5, 4.5])
                finally:
                    env.close()
                self.assertTrue(all(process.exitcode == 0 for process in env.processes))


if __name__ == '__main__':
    unittest.main()
