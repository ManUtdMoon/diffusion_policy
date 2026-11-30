import tempfile
import unittest
from unittest import mock

import gym
import numpy as np
import torch
from omegaconf import OmegaConf

from zprl.env_runner.kitchen_image_runner import KitchenImageRunner, _KitchenEvalEnv


class FakeKitchen(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(-1, 1, (9,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)})
        self.resets = []
        self.steps = 0

    def reset(self, task_id, seed):
        self.resets.append((task_id, seed))
        self.steps = 0
        return {'state': np.array([task_id], dtype=np.float32)}

    def step(self, action):
        self.steps += 1
        done = self.steps == 4
        return ({'state': np.array([self.steps], dtype=np.float32)}, 1., done,
                dict(task_reward=1., episode_success=True, **{'TimeLimit.truncated': done}))


class FakeVectorEnv:
    def __init__(self, env_fns, dummy_env_fn, context):
        self.n_envs = len(env_fns)
        self.dummy = dummy_env_fn()
        self.context = context
        self.batches = []
        self.actions = []
        self.closed = False

    def call_each(self, name, kwargs_list):
        assert name == 'set_episode'
        self.episodes = kwargs_list
        self.batches.append(kwargs_list)

    def reset(self):
        self.step_count = 0
        obs = {key: np.zeros((self.n_envs,) + space.shape, dtype=np.float32)
               for key, space in self.dummy.observation_space.items()}
        for key in obs:
            for index in range(obs[key].shape[1]):
                obs[key][:, index] = index
        self.obs = obs
        return obs

    def step(self, actions):
        self.actions.append(actions.copy())
        self.step_count += 1
        dones, infos = [], []
        for episode in self.episodes:
            task_id, seed = episode['task_id'], episode['seed']
            success = (task_id + seed) % 3 == 0
            dones.append(self.step_count == 2)
            infos.append({'episode_success': np.array([success])})
        return self.obs, np.zeros(self.n_envs), np.array(dones), infos

    def close(self):
        self.closed = True


class FakePolicy:
    device = torch.device('cpu')

    def __init__(self, n_obs_steps=2):
        self.reset_count = 0
        self.n_obs_steps = n_obs_steps

    def reset(self):
        self.reset_count += 1

    def predict_action(self, obs):
        assert not torch.is_grad_enabled()
        assert all(value.shape[1] == self.n_obs_steps for value in obs.values())
        assert all(value.dtype == torch.float32 for value in obs.values())
        assert obs['robot_qpos'][0, 0, 0] == 0
        batch_size = obs['robot_qpos'].shape[0]
        action = torch.arange(4, dtype=torch.float32)[None, :, None].expand(batch_size, 4, 9)
        return {'action': action}


class KitchenRunnerTest(unittest.TestCase):
    def make_runner(self, **kwargs):
        shape_meta = dict(obs=dict(image=dict(shape=[3, 8, 8]),
                                  robot_qpos=dict(shape=[9]),
                                  lang_emb=dict(shape=[None])), action=dict(shape=[9]))
        tasks = {f'task_{i}': dict(task_id=i, instruction=f'task {i}')
                 for i in (4, 1, 3, 0, 2)}
        with mock.patch('zprl.env_runner.kitchen_image_runner.AsyncVectorEnv', FakeVectorEnv), \
             mock.patch('zprl.env_runner.kitchen_image_runner.load_task_language',
                        return_value=({}, {'embedding_dim': 5})), \
             mock.patch('zprl.env_runner.kitchen_image_runner.KitchenImageWrapper') as simulator:
            runner = KitchenImageRunner(output_dir=tempfile.gettempdir(), tasks=tasks,
                                        shape_meta=shape_meta, n_obs_steps=2,
                                        n_action_steps=3, **kwargs)
            simulator.assert_not_called()
        self.assertIsNone(shape_meta['obs']['lang_emb']['shape'][0])
        self.assertEqual(runner.shape_meta['obs']['lang_emb']['shape'], [5])
        self.assertEqual(runner.env.context, 'spawn')
        self.addCleanup(runner.close)
        return runner

    def check_scores(self, runner, result):
        expected = []
        for task_id in range(5):
            score = np.mean([(task_id + seed) % 3 == 0 for seed in range(
                runner.test_start_seed, runner.test_start_seed + runner.n_test)])
            self.assertEqual(result[f'test/task-{task_id}_sr'], score)
            expected.append(score)
        self.assertAlmostEqual(result['test/mean_score'], np.mean(expected))
        self.assertEqual(len(result), 6)

    def test_default_25_workers_50_episodes_per_task(self):
        runner = self.make_runner()
        policy = FakePolicy()
        result = runner.run(policy)
        self.check_scores(runner, result)
        self.assertEqual(runner.env.n_envs, 25)
        self.assertEqual(policy.reset_count, 10)
        self.assertEqual(len(runner.env.actions), 20)
        self.assertEqual([batch[0]['task_id'] for batch in runner.env.batches],
                         [task_id for task_id in range(5) for _ in range(2)])
        for task_id in range(5):
            episodes = sum(runner.env.batches[task_id * 2:task_id * 2 + 2], [])
            self.assertEqual([episode['seed'] for episode in episodes], list(range(10000, 10050)))
        for action in runner.env.actions:
            self.assertEqual(action.shape, (25, 3, 9))
            np.testing.assert_array_equal(action[0, :, 0], [0, 1, 2])

    def test_repeated_run(self):
        runner = self.make_runner(n_envs=3, n_test=6, test_start_seed=7)
        policy = FakePolicy()
        first = runner.run(policy)
        self.check_scores(runner, first)
        self.assertEqual(first, runner.run(policy))
        self.assertEqual(policy.reset_count, 20)
        self.assertEqual([episode['seed'] for episode in runner.env.batches[1]], [10, 11, 12])

    def test_active_task_scores_and_episode_ids(self):
        for task_ids, expected_ids in [(1, [1]), (OmegaConf.create([1, 0]), [0, 1])]:
            with self.subTest(task_ids=task_ids):
                runner = self.make_runner(n_envs=2, n_test=2, task_ids=task_ids)
                result = runner.run(FakePolicy())
                self.assertEqual(len(runner.tasks), 5)
                self.assertEqual([e['task_id'] for e in runner.last_results],
                                 [i for i in expected_ids for _ in range(2)])
                scores = {}
                for i in expected_ids:
                    scores[f'test/task-{i}_sr'] = np.mean([
                        (i + seed) % 3 == 0 for seed in (10000, 10001)])
                scores['test/mean_score'] = np.mean(list(scores.values()))
                self.assertEqual(result, scores)

    def test_invalid_task_selection(self):
        for task_ids in ([], [1, 1], [5], True, '1'):
            with self.subTest(task_ids=task_ids), self.assertRaisesRegex(ValueError, 'task'):
                self.make_runner(task_ids=task_ids)

    def test_episode_count_must_be_divisible_by_workers(self):
        for n_envs, n_test in [(3, 5), (25, 2)]:
            with self.subTest(n_envs=n_envs, n_test=n_test), self.assertRaises(AssertionError):
                self.make_runner(n_envs=n_envs, n_test=n_test)

    def test_auto_reset_holds_terminal_until_next_scheduled_episode(self):
        native = FakeKitchen()
        env = _KitchenEvalEnv(native, n_obs_steps=2, n_action_steps=3)
        env.set_episode(task_id=2, seed=10)
        env.reset()
        self.assertFalse(env.step(np.zeros((3, 9)))[2])
        terminal = env.step(np.zeros((3, 9)))
        self.assertTrue(terminal[2])
        self.assertEqual(terminal[3]['executed_action_steps'], 1)
        for _ in range(3):
            np.testing.assert_array_equal(env.reset()['state'], terminal[0]['state'])
        self.assertEqual(native.steps, 4)
        self.assertEqual(native.resets, [(2, 10)])
        env.set_episode(task_id=4, seed=12)
        obs = env.reset()
        self.assertEqual(obs['state'][-1, 0], 4)
        self.assertEqual(native.steps, 0)
        self.assertEqual(native.resets, [(2, 10), (4, 12)])


if __name__ == '__main__':
    unittest.main()
