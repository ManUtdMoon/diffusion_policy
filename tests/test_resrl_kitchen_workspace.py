import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

from zprl.buffer.dense_episode_replay_buffer import ResRLDenseEpisodeReplayBuffer
from zprl.workspace.train_online_resrl_kitchen_workspace import PendingEpisode, prepare_episode


class KitchenResRLTest(unittest.TestCase):
    def test_collection_intervals_do_not_scale_with_task_count(self):
        OmegaConf.register_new_resolver('eval', eval, replace=True)
        with hydra.initialize_config_dir(version_base=None, config_dir=str(Path('zprl/config').resolve())):
            for task_ids, count in [('1', 1), ('[2,3]', 2), ('null', 5)]:
                cfg = hydra.compose(config_name='train_online_resrl_kitchen_workspace',
                                    overrides=[f'online_task.task_ids={task_ids}'])
                train = cfg.training
                self.assertEqual((train.training_freq, train.learning_start, train.eval_freq), (5000, 5000, 10000))
                self.assertEqual(train.num_steps * train.utd, 400000 * count)

    def test_representation_update_frequencies(self):
        OmegaConf.register_new_resolver('eval', eval, replace=True)
        with hydra.initialize_config_dir(version_base=None, config_dir=str(Path('zprl/config').resolve())):
            for mode, policy_freq in [('off', 2), ('td', 2), ('predict', 1)]:
                cfg = hydra.compose(config_name='train_online_resrl_kitchen_workspace',
                                    overrides=[f'res_policy.representation.mode={mode}'])
                train = cfg.training
                self.assertEqual((train.encoder_freq, train.policy_freq, train.target_freq), (1, policy_freq, 1))

    def test_cached_decisions_and_dense_bc_windows(self):
        class Encoder:
            device = torch.device('cpu')
            obs_feature_dim = 1

            def encode_obs(self, obs):
                assert not torch.is_grad_enabled()
                encoded.extend(obs['state'][:, 0, 0].tolist())
                return obs['state'][:, 0]

        # Two full decisions and an early stop after one step of the third.
        pending = PendingEpisode()
        encoded = []
        for start, length in [(0, 3), (3, 3), (6, 1)]:
            t = start + np.arange(3, dtype=np.float32)
            base = np.stack([t, t + 10], axis=1)
            ends = t[:length] == 6
            dense = dict(next_obs={'state': t[:length, None] + 1},
                         rewards=ends.astype(np.float32), terminated=ends, truncated=np.zeros_like(ends))
            pending.append(dense, np.array([100 + start]), base, -base)
        episode = prepare_episode(pending, Encoder(), 2, 0.5, 1, True)
        self.assertEqual(encoded, [1, 2, 4, 5, 7])
        np.testing.assert_array_equal(episode['steps']['obs_emb'][:, 0], [100, 1, 2, 103, 4, 5, 106, 7])

        replay = ResRLDenseEpisodeReplayBuffer(1, 3, 0.5, 'cpu', [1], buffer_size=8)
        replay.add_episode(episode)
        self.assertEqual(replay.size(), 7)
        with patch('torch.randint', return_value=torch.tensor([1, 2, 4, 6])):
            batch = replay.sample(4)
        residual, base, next_base = batch.actions.chunk(3, dim=1)
        torch.testing.assert_close(residual, -base)
        self.assertEqual(base[0].tolist(), [1, 11, 2, 12, 3, 13])
        self.assertEqual(next_base[0].tolist(), [4, 14, 5, 15, 6, 16])
        self.assertEqual(next_base[1].tolist(), [5, 15, 6, 16, 6, 16])
        self.assertEqual(base[-1].tolist(), [6, 16, 6, 16, 6, 16])
        self.assertEqual(batch.next_observations[:, 0].tolist(), [4, 5, 7, 7])
        self.assertEqual(batch.rewards[:, 0].tolist(), [0, 0, 0.25, 1])
        self.assertEqual(batch.discounts[:, 0].tolist(), [0.125, 0.125, 0.125, 0.5])
        self.assertEqual(batch.dones[:, 0].tolist(), [0, 0, 1, 1])

    def test_timeout_does_not_bootstrap_or_use_next_episode_bc(self):
        replay = ResRLDenseEpisodeReplayBuffer(1, 2, 0.9, 'cpu', [1, 2], buffer_size=8)
        for task_id, value in [(1, 1.), (1, 2.), (1, 3.), (2, 4.)]:
            steps = dict(obs_emb=np.array([[value], [value + 10]]),
                         base_actions=np.array([[value]]), res_actions=np.zeros((1, 1)),
                         rewards=np.zeros(1), terminated=np.array([False]),
                         truncated=np.array([True]), rtg=np.zeros(1))
            replay.add_episode(dict(steps=steps, task_id=task_id, episode_success=False))
        batch = replay.sample(16)
        self.assertTrue(batch.dones.all())
        self.assertEqual((batch.observations == 4.).sum().item(), 8)
        self.assertTrue((batch.observations >= 2.).all())
        torch.testing.assert_close(batch.next_observations, batch.observations + 10)
        torch.testing.assert_close(batch.actions[:, 2:], batch.observations.expand(-1, 4))

    def test_window_metadata_uses_raw_rewards_and_global_ids_after_wraparound(self):
        # gamma=0 hides every future reward from TD, but not from the success label.
        replay = ResRLDenseEpisodeReplayBuffer(1, 5, 0., 'cpu', [2, 3], buffer_size=18)
        for task_id, length, success in [(2, 2, False), (2, 8, True), (3, 8, False)]:
            last = np.arange(length) == length - 1
            steps = dict(obs_emb=(task_id * 100 + np.arange(length + 1, dtype=np.float32))[:, None],
                         base_actions=np.zeros((length, 1)), res_actions=np.zeros((length, 1)),
                         rewards=(last & success).astype(np.float32), terminated=last & success,
                         truncated=last & (not success), rtg=np.zeros(length))
            replay.add_episode(dict(steps=steps, task_id=task_id, episode_success=success))
        with patch('torch.randint', return_value=torch.arange(8)):
            batch, meta = replay.sample_with_metadata(16)
            torch.testing.assert_close(batch, replay.sample(16))
        self.assertEqual(meta['task_id'].tolist(), [2] * 8 + [3] * 8)
        self.assertEqual(meta['valid_steps'].tolist(), [5, 5, 5, 5, 4, 3, 2, 1] * 2)
        self.assertEqual(meta['success'].tolist(), [False] * 3 + [True] * 5 + [False] * 8)
        self.assertEqual(batch.rewards.sum().item(), 1)
        self.assertEqual(batch.dones.sum().item(), 10)
        for key, value in meta.items():
            self.assertEqual(value.device, batch.observations.device)
            self.assertEqual(value.dtype, torch.bool if key == 'success' else torch.long)
        torch.testing.assert_close(batch.next_observations[:, 0], batch.observations[:, 0] + meta['valid_steps'])

    @unittest.skipUnless(os.getenv('KITCHEN_ENV_TESTS') == '1', 'requires Kitchen EGL and base checkpoint')
    def test_real_rounds_and_checkpoint(self):
        for mode in ('off', 'td', 'predict'):
            with self.subTest(mode=mode):
                self._real_rounds_and_checkpoint(mode)

    def _real_rounds_and_checkpoint(self, mode):
        OmegaConf.register_new_resolver('eval', eval, replace=True)
        with hydra.initialize_config_dir(version_base=None, config_dir=str(Path('zprl/config').resolve())):
            cfg = hydra.compose(config_name='train_online_resrl_kitchen_workspace', overrides=[
                f'res_policy.representation.mode={mode}',
                'online_task.task_ids=[2,3]', 'training.n_envs_per_task=1', 'online_task.env_runner.n_envs=1',
                'online_task.env_runner.n_test=1', 'online_task.env_runner.max_steps=6',
                'online_task.env_runner.success_required_steps=7', 'training.num_steps=8',
                'training.training_freq=6', 'training.eval_freq=8', 'training.utd=0.5', 'training.batch_size=4',
                'training.buffer_size=32', 'training.debug=True', 'logging.mode=disabled'])
        with tempfile.TemporaryDirectory() as directory:
            ws = hydra.utils.get_class(cfg._target_)(cfg, output_dir=directory)
            ws.run()
            records = [json.loads(line) for line in (Path(directory) / 'logs.json.txt').read_text().splitlines()]
            self.assertEqual([r['info/global_update'] for r in records], [0, 3, 4])
            self.assertEqual([r['info/res_ratio'] for r in records[1:]], [0., 1.])
            self.assertEqual([r['info/pending_lengths'] for r in records[1:]], [[5, 5], [0, 0]])
            self.assertEqual((ws.num_episodes, ws.control_steps), (4, 24))
            for task_id in [2, 3]:
                for key, expected in [('chunk_step', [3, 4]), ('control_steps', [11, 12]),
                                      ('num_episodes', [1, 2]), ('num_successes', [0, 0])]:
                    self.assertEqual([r[f'info/task-{task_id}_{key}'] for r in records[1:]], expected)
            self.assertFalse(any(p.requires_grad for p in ws.policy.base_policy.parameters()))
            self.assertTrue(all(p.grad is None for p in ws.policy.base_policy.parameters()))
            self.assertEqual(ws.res_policy.encoder is not None, mode != 'off')
            self.assertEqual('loss/encoder_dyn_grad_norm' in records[-1], mode == 'predict')
            self.assertEqual([r['info/chunk_step'] for r in records if 'test/mean_score' in r], [0, 8])
            self.assertFalse((Path(directory) / 'eval_step_6.json').exists())
            for step in (0, 8):
                evaluation = json.loads((Path(directory) / f'eval_step_{step}.json').read_text())
                self.assertEqual([row['task_id'] for row in evaluation['episodes']], [2, 3])
            ws.save_checkpoint(tag='step_8', use_thread=False)
            with ws.get_checkpoint_path('step_8').open('rb') as file:
                payload = torch.load(file, map_location='cpu', pickle_module=dill)
            states = payload['state_dicts']
            expected_keys = {'res_policy', 'q_optimizer', 'actor_optimizer', 'alpha_optimizer'}
            if mode == 'predict':
                expected_keys.add('encoder_optimizer')
            self.assertEqual(set(states), expected_keys)
            policy_steps = 4 if mode == 'predict' else 2
            for key, count in [('q_optimizer', 4), ('actor_optimizer', policy_steps), ('alpha_optimizer', policy_steps)]:
                self.assertEqual(next(iter(states[key]['state'].values()))['step'].item(), count)
            restored = type(ws)(payload['cfg'], output_dir=directory)
            policy = ws.res_policy
            restored.setup_res_policy(ws.policy.base_policy)
            restored.load_payload(payload)
            self.assertEqual((restored.global_step, restored.global_update), (8, 4))
            for key in states:
                torch.testing.assert_close(getattr(restored, key).state_dict(), getattr(ws, key).state_dict())
            if mode == 'td':
                for param in restored.res_policy.encoder.parameters():
                    self.assertEqual(restored.q_optimizer.state[param]['step'].item(), 4)
            if mode == 'predict':
                for param in restored.res_policy.prediction_parameters():
                    self.assertEqual(restored.encoder_optimizer.state[param]['step'].item(), 4)
            inputs = torch.randn(2, policy.obs_dim + policy.action_dim, device=policy.device)
            with torch.no_grad():
                restored.res_policy.eval()
                torch.testing.assert_close(restored.res_policy.predict_res_naction(inputs, argmax=True),
                                           policy.predict_res_naction(inputs, argmax=True), rtol=0, atol=0)
