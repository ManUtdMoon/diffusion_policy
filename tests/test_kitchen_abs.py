import copy
import unittest

import numpy as np

from scripts.convert_kitchen_abs import controller_spec, convert_actions, processed, restore


class KitchenAbsoluteConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gym
            import mj_envs
        except ModuleNotFoundError as error:
            raise unittest.SkipTest(f'Kitchen simulator unavailable: {error}')
        cls.wrapper = gym.make('kitchen_knob1_on-v3')
        cls.env = cls.wrapper.unwrapped
        cls.spec = controller_spec(cls.env)

    @classmethod
    def tearDownClass(cls):
        cls.wrapper.close()

    def episode(self):
        state = self.env.get_env_state()
        qpos = np.stack([state['qpos'], state['qpos'].copy()])
        qpos[1, :7] += .01
        return dict(actions=np.array([[3., -3., .5, -.5, 0., .1, -.1, 1., -1.],
                                      [-.2, .2, 0., 0., .3, -.3, 0., -1., 1.]]),
                    observations=np.full((2, 72), 999.), init_state_dict=state,
                    env_infos=dict(env_state=dict(qpos=qpos),
                                   obs_dict=dict(qpos=np.stack([qpos[1], qpos[1]]))))

    def test_native_controls_use_pre_action_state_and_clip_velocity(self):
        episode = self.episode()
        original = episode['actions'].copy()
        targets = convert_actions(episode, self.spec)
        for step, action in enumerate(original):
            self.env.sim.data.qpos[:] = episode['env_infos']['env_state']['qpos'][step]
            np.testing.assert_allclose(targets[step], processed(self.env, action), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(episode['actions'], original)
        self.assertEqual(targets.dtype, np.float64)
        clipped = copy.deepcopy(episode)
        clipped['actions'] = np.clip(clipped['actions'], -1, 1)
        np.testing.assert_array_equal(convert_actions(clipped, self.spec), targets)

    def test_rejects_shifted_state_and_nonfinite_action(self):
        episode = self.episode()
        episode['env_infos']['obs_dict']['qpos'][0, 0] += .2
        with self.assertRaises(AssertionError):
            convert_actions(episode, self.spec)
        episode = self.episode()
        episode['actions'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            convert_actions(episode, self.spec)

    def test_restore_clears_previous_controls_and_solver_state(self):
        state = self.env.get_env_state()
        restore(self.env, state)
        self.env.step(np.ones(9))
        restore(self.env, state)
        np.testing.assert_array_equal(self.env.sim.data.qpos, state['qpos'])
        np.testing.assert_array_equal(self.env.sim.data.qvel, state['qvel'])
        np.testing.assert_array_equal(self.env.sim.data.ctrl, np.zeros(9))
        self.assertEqual(self.env.sim.data.time, 0)


if __name__ == '__main__':
    unittest.main()
