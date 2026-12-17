import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

from zprl.buffer.dense_episode_replay_buffer import TaskBucketDenseEpisodeReplayBuffer
from zprl.policy.noise_policy import DSRLActor, NoisePolicy, SumPolicy
from zprl.workspace.train_online_dsrl_kitchen_workspace import (
    PendingEpisode, TrainOnlineDSRLKitchenWorkspace, encode_timeouts, noise_batch, prepare_episode)


def config(*overrides):
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(Path('zprl/config').resolve())):
        cfg = hydra.compose(config_name='train_online_dsrl_kitchen_workspace', overrides=list(overrides))
    OmegaConf.resolve(cfg)
    return cfg


class KitchenDSRLTest(unittest.TestCase):
    def test_task_budgets_and_chunk_discount(self):
        for task_ids, count, label in [('0', 1, '0'), ('[2,3]', 2, '2-3'), ('null', 5, 'all')]:
            cfg = config(f'online_task.task_ids={task_ids}', 'n_action_steps=3', 'single_gamma=0.5')
            self.assertEqual(cfg.logging.name.split('_', 1)[1], f'{cfg.name}_{cfg.task_name}_task_{label}')
            self.assertIs(hydra.utils.get_class(cfg._target_), TrainOnlineDSRLKitchenWorkspace)
            self.assertEqual(cfg.training.n_envs, count * cfg.training.n_envs_per_task)
            self.assertEqual(cfg.training.num_steps, count * 100000)
            self.assertEqual(cfg.training.learning_start, cfg.training.training_freq)
            self.assertEqual(cfg.training.bootstrap_at_done, 'truncated')
            self.assertEqual(cfg.noise_policy.gamma, 0.125)

    def test_warmup_and_actor_store_unscaled_noise(self):
        class Base(torch.nn.Module):
            action_dim = 2
            horizon = 4
            normalizer = {}

            def encode_obs(self, obs):
                return obs

            def conditional_predict_from_noise(self, obs_emb, noise):
                self.noise = noise
                return dict(action=noise[:, :3])

        base = Base()
        policy = NoisePolicy(obs_dim=3, action_dim=4, hidden_dim=8)
        self.assertIs(type(policy.actor), DSRLActor)
        self.assertEqual((policy.actor.log_std_min, policy.actor.log_std_max), (-20., 2.))
        combined = SumPolicy(noise_scale=1.5, n_noise_steps=2, base_policy=base, noise_policy=policy)
        obs = torch.zeros(1, 3)
        gaussian = torch.tensor([[-2., 0., 0.75, 2.]])
        actor = torch.tensor([[0.1, 0.2, -0.3, -0.4]])
        with patch.object(policy, 'predict_noise', return_value=actor), \
                patch('torch.randn_like', return_value=gaussian):
            for perturb, expected in [(False, gaussian.clamp(-1.5, 1.5) / 1.5), (True, actor)]:
                result = combined.predict_train_action(obs, perturb=perturb)
                torch.testing.assert_close(result['nnoise'], expected)
                torch.testing.assert_close(base.noise, expected.reshape(1, 2, 2).repeat(1, 2, 1) * 1.5)

    def test_one_noise_per_decision_and_timeout_bootstrap(self):
        replay = TaskBucketDenseEpisodeReplayBuffer(1, 1, 0.125, 'cpu', [2, 3], buffer_size=12)
        pending = PendingEpisode()
        pending.append(np.array([1., 2.]), np.array([0.1, 0.2]), 0., 3)
        pending.append(np.array([3., 4.]), np.array([0.3, 0.4]), 0.5, 2)
        self.assertEqual(len(pending), 5)
        episode = prepare_episode(pending, 0.5, 2, episode_success=True, truncated=False)
        np.testing.assert_allclose(episode['steps']['rtg'], [0.0625, 0.5])
        replay.add_episode(episode)
        self.assertEqual(replay.size(), 2)
        with patch('torch.randint', return_value=torch.arange(2)):
            batch = noise_batch(replay.sample(2))
        torch.testing.assert_close(batch.actions, torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
        torch.testing.assert_close(batch.next_observations, torch.tensor([[3., 4.], [0., 0.]]))
        self.assertEqual(batch.rewards[:, 0].tolist(), [0., 0.5])
        self.assertEqual(batch.dones[:, 0].tolist(), [0., 1.])
        self.assertEqual(batch.discounts[:, 0].tolist(), [0.125, 0.25])

        timeout = PendingEpisode()
        timeout.append(np.array([5., 6.]), np.array([-0.1, -0.2]), 0., 1)
        replay.add_episode(prepare_episode(timeout, 0.5, 3, episode_success=False, truncated=True,
                                           terminal_emb=np.array([7., 8.])))
        sampled = replay.sample(8)
        batch = noise_batch(sampled)
        rows = batch.observations[:, 0] == 5
        self.assertEqual(rows.sum().item(), 4)
        self.assertFalse(batch.dones[rows].any())
        self.assertTrue(noise_batch(sampled, 'never').dones[rows].all())
        torch.testing.assert_close(batch.next_observations[rows], torch.tensor([[7., 8.]]).expand(4, -1))
        torch.testing.assert_close(batch.discounts[rows], torch.full((4, 1), 0.5))

    def test_encode_only_timeout_workers_before_reset(self):
        class Base:
            device = torch.device('cpu')

            def encode_obs(self, obs):
                assert not torch.is_grad_enabled()
                self.shape = obs['state'].shape
                return obs['state'].flatten(1)

        base = Base()
        infos = [{}, {'TimeLimit.truncated': True,
                      'terminal_observation': {'state': np.array([[1.], [2.]])}},
                 {'TimeLimit.truncated': False},
                 {'TimeLimit.truncated': True,
                  'terminal_observation': {'state': np.array([[3.], [4.]])}}]
        self.assertEqual(encode_timeouts(base, [{}]), {})
        encoded = encode_timeouts(base, infos)
        self.assertEqual(base.shape, (2, 2, 1))
        self.assertEqual(set(encoded), {1, 3})
        np.testing.assert_array_equal(encoded[1], [1., 2.])
        np.testing.assert_array_equal(encoded[3], [3., 4.])

    def test_target_uses_executed_duration_on_timeout(self):
        policy = NoisePolicy(obs_dim=2, action_dim=1, hidden_dim=8, gamma=0.125)
        replay = TaskBucketDenseEpisodeReplayBuffer(1, 1, policy.gamma, 'cpu', [1], buffer_size=4)
        pending = PendingEpisode()
        pending.append(np.array([1., 2.]), np.array([0.2]), 0., 1)
        replay.add_episode(prepare_episode(pending, 0.5, 1, False, True, np.array([3., 4.])))
        sampled = replay.sample(1)
        zeros = torch.zeros(1, 1)
        with patch.object(policy, '_sample_log_prob', return_value=(zeros, zeros, zeros)), \
                patch.object(policy.q_targets, 'forward', return_value=torch.full((2, 1, 1), 2.)):
            self.assertEqual(policy.compute_critic_loss(noise_batch(sampled))[1]['q_target'], 1.)
            self.assertEqual(policy.compute_critic_loss(noise_batch(sampled, 'never'))[1]['q_target'], 0.)

    def test_update_schedule_on_cpu(self):
        cfg = config('training.device=cpu', 'training.debug=true', 'training.batch_size=4',
                     'training.policy_freq=2', 'training.target_freq=2',
                     'noise_policy.num_qs=2', 'noise_policy.hidden_dim=16')
        ws = TrainOnlineDSRLKitchenWorkspace(cfg)
        policy = ws.noise_policy = hydra.utils.instantiate(cfg.noise_policy, obs_dim=2, action_dim=1)
        optimizers = policy.get_optimizer(cfg.training.policy_lr, cfg.training.q_lr)
        ws.q_optimizer = optimizers['q_optimizer']
        ws.actor_optimizer = optimizers['actor_optimizer']
        ws.alpha_optimizer = optimizers['alpha_optimizer']
        replay = TaskBucketDenseEpisodeReplayBuffer(1, 1, policy.gamma, 'cpu', [1], buffer_size=8)
        pending = PendingEpisode()
        pending.append(np.array([1., 2.]), np.array([0.2]), 1., 1)
        replay.add_episode(prepare_episode(pending, cfg.single_gamma, 1, True, False))
        with patch.object(policy, 'target_update', wraps=policy.target_update) as update:
            self.assertNotIn('loss/actor_loss', ws._update(replay, 1))
            metrics = ws._update(replay, 3)
            update.assert_called_once()
        self.assertEqual(ws.global_update, 3)
        self.assertIn('loss/alpha_loss', metrics)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertTrue(all(p.grad is None for p in policy.q_targets.parameters()))
        self.assertTrue(all(p.requires_grad for p in policy.qs.parameters()))

    def test_launcher_single_task_alpha_sweep(self):
        env = dict(os.environ, GPUS='2 3', SEEDS='40 50 60')
        output = subprocess.check_output(['bash', 'run_dsrl_kitchen.sh', '--dry-run'],
                                         text=True, env=env)
        jobs = [shlex.split(line) for line in output.splitlines()]
        self.assertTrue(all('--config-name=train_online_dsrl_kitchen_workspace' in job for job in jobs))
        expected = {(task, seed, alpha, auto) for task in (3, 4) for seed in (40, 50, 60)
                    for alpha, auto in ((0.1, False), (0.01, False), (0.1, True))}
        self.assertEqual(len(jobs), len(expected))
        configs = [config(*job[3:]) for job in jobs]
        self.assertEqual({(c.online_task.task_ids, c.training.seed, c.noise_policy.init_alpha,
                           c.noise_policy.auto_alpha) for c in configs}, expected)
        self.assertEqual(len({next(arg for arg in job if arg.startswith('hydra.run.dir=')) for job in jobs}),
                         len(expected))
        for cfg in configs:
            self.assertEqual((cfg.training.noise_scale, cfg.noise_policy.num_qs), (2.0, 10))
            self.assertTrue(cfg.logging.name.endswith(f'_task_{cfg.online_task.task_ids}'), cfg.logging.name)
        for gpu in ('cuda:2', 'cuda:3'):
            self.assertEqual(sum(c.training.device == gpu for c in configs), len(expected) // 2)

    @unittest.skipUnless(os.getenv('KITCHEN_ENV_TESTS') == '1', 'requires Kitchen EGL and base checkpoint')
    def test_real_rounds_and_checkpoint(self):
        cfg = config('online_task.task_ids=[2,3]', 'training.n_envs_per_task=1',
                     'online_task.env_runner.n_envs=1', 'online_task.env_runner.n_test=1',
                     'online_task.env_runner.max_steps=6', 'online_task.env_runner.success_required_steps=7',
                     'training.num_steps=8', 'training.training_freq=6', 'training.utd=0.5',
                     'training.policy_freq=2', 'training.batch_size=4', 'training.buffer_size=32',
                     'noise_policy.hidden_dim=32', 'noise_policy.num_qs=2', 'n_noise_steps=2',
                     'training.debug=True', 'training.save_checkpoint=True', 'logging.mode=disabled')
        with tempfile.TemporaryDirectory() as directory:
            ws = hydra.utils.get_class(cfg._target_)(cfg, output_dir=directory)
            ws.run()
            records = [json.loads(line) for line in (Path(directory) / 'logs.json.txt').read_text().splitlines()]
            self.assertEqual([r['info/global_update'] for r in records], [0, 3, 4])
            self.assertEqual([r['info/pending_lengths'] for r in records[1:]], [[5, 5], [0, 0]])
            self.assertEqual((ws.num_episodes, ws.control_steps), (4, 24))
            for task_id in [2, 3]:
                self.assertEqual(records[-1][f'info/task-{task_id}_control_steps'], 12)
                self.assertIn(f'test/task-{task_id}_sr', records[-1])
            self.assertFalse(any(p.requires_grad for p in ws.policy.base_policy.parameters()))
            self.assertEqual(ws.noise_policy.action_dim, 18)
            with ws.get_checkpoint_path('step_8').open('rb') as file:
                payload = torch.load(file, map_location='cpu', pickle_module=dill)
            states = payload['state_dicts']
            self.assertEqual(set(states), {'noise_policy', 'q_optimizer', 'actor_optimizer', 'alpha_optimizer'})
            restored = hydra.utils.instantiate(payload['cfg'].noise_policy, obs_dim=ws.noise_policy.obs_dim,
                                               action_dim=ws.noise_policy.action_dim)
            restored.load_state_dict(states['noise_policy'])
            for key, value in ws.noise_policy.state_dict().items():
                torch.testing.assert_close(value.cpu(), restored.state_dict()[key])
