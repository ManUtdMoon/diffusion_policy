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

from zprl.workspace.train_online_bon_kitchen_workspace import PendingEpisode, prepare_episode


class ReplayProbe:
    """Exercise the MC consumer with a fixed real window from the last submission."""
    def __init__(self, n_obs_steps, n_action_steps, gamma, device, buffer_size, task_ids):
        assert task_ids == [1]
        self.horizon = n_action_steps
        self.gamma = gamma
        self.device = device

    def add_episode(self, episode):
        steps = episode['steps']
        assert episode['task_id'] == 1 and not episode['episode_success']
        assert len(steps['actions']) == 6 and steps['truncated'].sum() == 1
        assert len(steps['obs_emb']) == 7 and 'next_obs_emb' not in steps
        assert steps['truncated'][-1] and not steps['terminated'].any()
        end = self.horizon - 1
        self.window = dict(obs_emb=steps['obs_emb'][0], next_obs_emb=steps['obs_emb'][end + 1],
                           actions=steps['actions'][:self.horizon], valid_steps=np.int64(self.horizon),
                           rewards=np.float32(0), terminated=steps['terminated'][end],
                           discounts=np.float32(self.gamma ** self.horizon),
                           dones=steps['terminated'][end],
                           truncated=steps['truncated'][end], rtg=steps['rtg'][0])

    def sample(self, batch_size):
        return {k: torch.as_tensor(v, device=self.device).expand(batch_size, *v.shape)
                for k, v in self.window.items()}


class KitchenWorkspaceTest(unittest.TestCase):
    def test_prepare_episode_uses_terminal_frame_and_control_step_rtg(self):
        class Base:
            device = torch.device('cpu')

            def encode_obs(self, obs):
                self.batch_lengths.append(len(obs['state']))
                assert not torch.is_grad_enabled()
                return obs['state'][:, 0] * 2

            def normalize(self, action):
                return action / 10

        base = Base()
        base.normalizer = {'action': base}
        base.batch_lengths = []
        reset = {'state': np.array([[[42.], [0.]]], dtype=np.float32)}
        pending = PendingEpisode.from_reset(reset, 0)
        reset['state'].fill(-1)
        for values, rewards, ends in [([1, 2], [0, 0], [False, False]), ([3], [1], [True])]:
            obs = np.asarray(values, dtype=np.float32)[:, None]
            pending.chunks.append(dict(next_obs={'state': obs}, actions=10 * obs,
                                       rewards=np.asarray(rewards), terminated=np.asarray(ends),
                                       truncated=np.zeros(len(ends), dtype=bool)))
        episode = prepare_episode(pending, base, 3, 0.5, task_id=1, episode_success=True)
        self.assertEqual(base.batch_lengths, [3, 1])
        steps = episode['steps']
        self.assertNotIn('next_obs_emb', steps)
        np.testing.assert_array_equal(steps['obs_emb'][:, 0], [0, 2, 4, 6])
        np.testing.assert_array_equal(steps['actions'][:, 0], [1, 2, 3])
        np.testing.assert_array_equal(steps['rtg'], [.25, .5, 1])

    @unittest.skipUnless(os.getenv('KITCHEN_ENV_TESTS') == '1', 'requires Kitchen EGL and base checkpoint')
    def test_real_rounds_with_interface_probe(self):
        OmegaConf.register_new_resolver('eval', eval, replace=True)
        with hydra.initialize_config_dir(version_base=None, config_dir=str(Path('zprl/config').resolve())):
            cfg = hydra.compose(config_name='train_online_bon_kitchen_workspace', overrides=[
                'policy.value_method=mc',
                'online_task.task_ids=1', 'online_task.n_envs=2', 'online_task.env_runner.n_envs=1',
                'online_task.env_runner.n_test=1', 'online_task.env_runner.max_steps=6',
                'online_task.env_runner.success_required_steps=7', 'training.num_steps=8',
                'training.training_freq=6', 'training.utd=0.5', 'training.batch_size=4',
                'training.debug=True', 'logging.mode=disabled'])
        with tempfile.TemporaryDirectory() as directory, patch(
                'zprl.workspace.train_online_bon_kitchen_workspace.TaskBucketDenseEpisodeReplayBuffer', ReplayProbe):
            ws = hydra.utils.get_class(cfg._target_)(cfg, output_dir=directory)
            ws.run()
            records = [json.loads(line) for line in (Path(directory) / 'logs.json.txt').read_text().splitlines()]
            self.assertEqual([r['info/chunk_step'] for r in records], [0, 6, 8])
            self.assertEqual([r['info/global_step'] for r in records], [0, 30, 40])
            self.assertEqual([r['info/global_update'] for r in records], [0, 3, 4])
            for record in records:
                self.assertEqual({key for key in record if key.startswith('test/')},
                                 {'test/mean_score', 'test/mean_delta', 'test/task-1_sr'})
                self.assertEqual(record['test/mean_delta'],
                                 record['test/mean_score'] - records[0]['test/mean_score'])
            self.assertEqual([r['info/pending_lengths'] for r in records[1:]], [[5, 5], [0, 0]])
            self.assertEqual((ws.num_episodes, ws.control_steps), (4, 24))
            self.assertTrue((Path(directory) / 'eval_step_8.json').is_file())
            evaluation = json.loads((Path(directory) / 'eval_step_8.json').read_text())
            self.assertEqual(evaluation['metrics'],
                             {key: value for key, value in records[-1].items() if key.startswith('test/')})
            with ws.get_checkpoint_path('step_8').open('rb') as file:
                payload = torch.load(file, map_location='cpu', pickle_module=dill)
            self.assertEqual(dill.loads(payload['pickles']['global_step']), 8)
            self.assertEqual(set(payload['state_dicts']), {'critic', 'q_optimizer'})
            self.assertEqual(payload['cfg'].online_task.base_ckpt, cfg.online_task.base_ckpt)
            base = ws.policy.base_policy
            critic = hydra.utils.instantiate(
                payload['cfg'].critic, obs_dim=base.obs_feature_dim * base.n_obs_steps,
                action_dim=base.action_dim, n_action_steps=base.n_action_steps)
            critic.load_state_dict(payload['state_dicts']['critic'])
            for key, value in ws.critic.state_dict().items():
                torch.testing.assert_close(value.cpu(), critic.state_dict()[key])
