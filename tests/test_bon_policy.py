import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from zprl.policy.base_image_policy import BaseImagePolicy
from zprl.policy.bon_policy import BoNCritic, BoNPolicy
from zprl.workspace.base_workspace import BaseWorkspace


class FixedCandidates(BaseImagePolicy):
    """Two chunks differ only in their last control step."""
    n_obs_steps = 1
    obs_feature_dim = 1
    action_dim = 1
    n_action_steps = 2

    def __init__(self):
        super().__init__()
        self.normalizer = nn.Linear(1, 1)
        self.encode_calls = 0
        self.decode_calls = 0

    def encode_obs(self, obs):
        self.encode_calls += 1
        return obs['state'][:, 0]

    def conditional_predict_k(self, obs_emb, num_candidates):
        self.decode_calls += 1
        bank = obs_emb.new_zeros((2, 2, 2, 1))
        bank[0, 1, -1] = 1.
        bank[1, 0, -1] = 1.
        naction = bank[:, :num_candidates]
        return {'naction': naction, 'action': 10 - 3 * naction}


class BoNPolicyTest(unittest.TestCase):
    def test_mc_update_and_candidate_selection(self):
        torch.manual_seed(7)
        base = FixedCandidates()
        critic = BoNCritic(obs_dim=1, action_dim=1, n_action_steps=2, hidden_dim=16)
        policy = BoNPolicy(base, critic, num_candidates=2).train()
        self.assertEqual(critic.q.num_qs, 2)
        self.assertFalse(base.training or base.normalizer.training)
        self.assertTrue(all(not p.requires_grad for p in base.parameters()))
        obs = {'state': torch.zeros(2, 1, 1)}
        initial = policy.predict_action(obs)
        self.assertEqual((base.encode_calls, base.decode_calls), (1, 1))
        torch.testing.assert_close(initial['selected_index'], torch.tensor([0, 0]))
        torch.testing.assert_close(initial['q'], torch.zeros(2))

        batch = dict(obs_emb=obs['state'][:, 0], actions=initial['naction'],
                     rtg=torch.tensor([0., 0.75]))
        optimizer = critic.get_optimizer(q_lr=0.02)['q_optimizer']
        for i in range(30):
            loss, _ = critic.compute_critic_loss(batch)
            if i == 0:
                self.assertAlmostEqual(loss.item(), 0.75 ** 2 / 2)
            optimizer.zero_grad()
            loss.backward()
            if i == 0:
                grad = critic.q.net[-1].bias.grad.flatten()
                torch.testing.assert_close(grad, torch.full((2,), -0.375))
            optimizer.step()
        self.assertEqual((base.encode_calls, base.decode_calls), (1, 1))
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        selected = policy.predict_action(obs)
        torch.testing.assert_close(selected['selected_index'], torch.tensor([1, 0]))
        torch.testing.assert_close(selected['naction'][:, -1, 0], torch.ones(2))
        torch.testing.assert_close(selected['action'], 10 - 3 * selected['naction'])
        self.assertFalse(selected['q'].requires_grad)

    def test_iql_expectile_chunk_backup_and_target_update(self):
        critic = BoNCritic(obs_dim=1, action_dim=1, n_action_steps=2, hidden_dim=8,
                           value_method='iql', target_update_rate=0.25)
        for target, online in zip(critic.target_q.parameters(), critic.q.parameters()):
            torch.testing.assert_close(target, online)
            self.assertFalse(target.requires_grad)
        # V(s) = s and target Q heads predict 2 and 3 for each replay action.
        critic.v = nn.Linear(1, 1)
        with torch.no_grad():
            critic.v.weight.fill_(1.)
            critic.v.bias.zero_()
            critic.target_q.net[-1].bias[:, 0, 0] = torch.tensor([2., 3.])
        batch = dict(obs_emb=torch.tensor([[0.], [2.], [3.]], requires_grad=True),
                     next_obs_emb=torch.tensor([[8.], [10.], [12.]], requires_grad=True),
                     actions=torch.zeros(3, 2, 1, requires_grad=True),
                     rewards=torch.tensor([0., 1., 0.]), discounts=torch.tensor([0.25, 0.5, 0.5]),
                     dones=torch.tensor([False, True, False]))
        v_loss, info = critic.compute_value_loss(batch)
        self.assertEqual(info['v_target'].item(), 2.)
        torch.testing.assert_close(v_loss, torch.tensor((0.75 * 4 + 0.25) / 3))
        v_loss.backward()
        self.assertTrue(all(p.grad is None for p in critic.q.parameters()))
        torch.testing.assert_close(critic.v.bias.grad, torch.tensor([-2.5 / 3]))
        critic.zero_grad()

        # Targets are [0.5**2 * 8, 1, 0.5 * 12] for continuing, successful and timed-out chunks.
        q_loss, info = critic.compute_critic_loss(batch)
        torch.testing.assert_close(info['q_target'], torch.tensor(3.))
        torch.testing.assert_close(q_loss, torch.tensor(41. / 3))
        q_loss.backward()
        self.assertTrue(all(p.grad is None for p in critic.v.parameters()))
        self.assertTrue(all(p.grad is None for p in critic.target_q.parameters()))
        for key in ('obs_emb', 'next_obs_emb', 'actions'):
            self.assertIsNone(batch[key].grad)
        optimizer = critic.get_optimizer(0.01)['q_optimizer']
        optimizer.step()
        old_target = critic.target_q.net[-1].bias.detach().clone()
        critic.update_target_q()
        torch.testing.assert_close(critic.target_q.net[-1].bias,
                                   0.75 * old_target + 0.25 * critic.q.net[-1].bias)

    def test_selection_uses_lower_q_for_each_candidate(self):
        critic = BoNCritic(obs_dim=1, action_dim=1, n_action_steps=2)
        policy = BoNPolicy(FixedCandidates(), critic, num_candidates=2)
        # Last action 0 scores (1, 1), last action 1 scores (4, 0).
        def disagree(obs_emb, action):
            last = action[:, -1:]
            return torch.stack([1 + 3 * last, 1 - last])

        with patch.object(critic.q, 'forward', side_effect=disagree):
            result = policy.predict_action({'state': torch.zeros(2, 1, 1)})
        torch.testing.assert_close(result['selected_index'], torch.tensor([0, 1]))
        torch.testing.assert_close(result['q'], torch.ones(2))

    def test_single_candidate_and_invalid_configuration(self):
        base = FixedCandidates()
        critic = BoNCritic(obs_dim=1, action_dim=1, n_action_steps=2, num_qs=1)
        policy = BoNPolicy(base, critic, num_candidates=1)
        result = policy.predict_action({'state': torch.zeros(2, 1, 1)})
        torch.testing.assert_close(result['selected_index'], torch.tensor([0, 0]))
        with self.assertRaises(ValueError):
            BoNPolicy(base, critic, num_candidates=0)
        for kwargs in [dict(value_method='td'), dict(num_qs=0)]:
            with self.assertRaises(ValueError):
                BoNCritic(obs_dim=1, action_dim=1, n_action_steps=2, **kwargs)

    def test_workspace_checkpoint_restores_only_critic_and_optimizer(self):
        dims = dict(obs_dim=1, action_dim=1, n_action_steps=2, hidden_dim=8)
        obs = {'state': torch.zeros(2, 1, 1)}
        with tempfile.TemporaryDirectory() as directory:
            ws = BaseWorkspace(cfg={}, output_dir=directory)
            ws.critic = BoNCritic(**dims)
            ws.policy = BoNPolicy(FixedCandidates(), ws.critic, num_candidates=2)
            ws.q_optimizer = ws.critic.get_optimizer(0.01)['q_optimizer']
            naction = ws.policy.predict_action(obs)['naction']
            loss, _ = ws.critic.compute_critic_loss(dict(
                obs_emb=obs['state'][:, 0], actions=naction, rtg=torch.ones(2)))
            loss.backward()
            ws.q_optimizer.step()
            expected = ws.policy.predict_action(obs)
            path = ws.save_checkpoint(use_thread=False)

            restored = BaseWorkspace(cfg={}, output_dir=directory)
            restored.critic = BoNCritic(**dims)
            restored.q_optimizer = restored.critic.get_optimizer(0.01)['q_optimizer']
            payload = restored.load_checkpoint(path)
            self.assertEqual(set(payload['state_dicts']), {'critic', 'q_optimizer'})
            self.assertEqual(set(payload['state_dicts']['critic']),
                             {'q.' + key for key in ws.critic.q.state_dict()})
            policy = BoNPolicy(FixedCandidates(), restored.critic, num_candidates=2)
            result = policy.predict_action(obs)
            for key in expected:
                torch.testing.assert_close(result[key], expected[key])
