import unittest
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

from zprl.buffer.dense_episode_replay_buffer import ResRLDenseEpisodeReplayBuffer
from zprl.policy.residue_policy import ResiduePolicy
from zprl.workspace.train_online_resrl_kitchen_workspace import TrainOnlineResRLKitchenWorkspace


def make_policy(**kwargs):
    # Two frames of [vision (3), language (2), qpos (1)], five scalar actions.
    representation = dict(mode='td', latent_dim=8, action_latent_dim=4,
                          n_obs_steps=2, lang_dim=2, qpos_dim=1)
    return ResiduePolicy(obs_dim=12, action_dim=5, hidden_dim=16, q_ent=False, tau=0.25,
                         representation=representation, **kwargs)


def dense_batch(success=True):
    replay = ResRLDenseEpisodeReplayBuffer(2, 5, 0.5, 'cpu', [2], buffer_size=9)
    last = np.arange(8) == 7
    steps = dict(obs_emb=np.arange(54, dtype=np.float32).reshape(9, 6) / 54,
                 base_actions=np.arange(1, 9, dtype=np.float32)[:, None] - 0.5,
                 res_actions=np.ones((8, 1), dtype=np.float32),
                 rewards=(last & success).astype(np.float32), terminated=last & success,
                 truncated=last & (not success), rtg=np.zeros(8))
    replay.add_episode(dict(steps=steps, task_id=2, episode_success=success))
    with patch('torch.randint', return_value=torch.tensor([2, 3, 5, 7])):
        return replay.sample(4)


class ResRLRepresentationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_off_preserves_initialization_and_optimizer(self):
        torch.manual_seed(7)
        original = ResiduePolicy(12, 5, hidden_dim=16)
        torch.manual_seed(7)
        off = ResiduePolicy(12, 5, hidden_dim=16, representation={'mode': 'off'})
        torch.testing.assert_close(original.state_dict(), off.state_dict(), rtol=0, atol=0)
        opt = off.get_optimizer(1e-4, 1e-4)['q_optimizer']
        self.assertEqual(opt.param_groups[0]['params'], list(off.qs.parameters()))
        with self.assertRaises(ValueError):
            make_policy(select_rollout=True)
        with self.assertRaises(ValueError):
            ResiduePolicy(12, 5, representation={'mode': 'predict'})

    def test_architecture_and_actor_inputs(self):
        policy = make_policy()
        enc = policy.encoder
        block = [nn.Linear, nn.LayerNorm, nn.SiLU]
        self.assertEqual(list(map(type, enc.state)), block * 3)
        self.assertEqual(list(map(type, enc.action)), [nn.Linear, nn.SiLU])
        self.assertEqual(list(map(type, enc.joint)), block * 2 + [nn.Linear])
        for encoder in (enc, policy.encoder_target):
            norms = [m for m in encoder.modules() if isinstance(m, nn.LayerNorm)]
            self.assertEqual(len(norms), 5)
            for norm in norms:
                self.assertFalse(norm.elementwise_affine)
                self.assertIsNone(norm.weight)
                self.assertIsNone(norm.bias)
        for module in (enc.state, enc.joint):
            self.assertEqual([m.out_features for m in module if isinstance(m, nn.Linear)], [16, 16, 8])
        batch = dense_batch()
        obs = batch.observations
        base = batch.actions[:, 5:10]
        actor_input = torch.cat([enc.state(obs), obs[:, 9:11], base], dim=-1)
        raw_input = torch.cat([obs, base], dim=-1)
        torch.testing.assert_close(policy.predict_res_naction(raw_input, argmax=True),
                                   policy.actor.get_eval_action(actor_input))
        with patch.object(policy.actor, 'get_action', wraps=policy.actor.get_action) as sample:
            policy.predict_res_naction(raw_input)
            policy.compute_actor_loss(batch)
            policy.compute_alpha_loss(batch)
        self.assertEqual(sample.call_count, 3)
        for call in sample.call_args_list:
            torch.testing.assert_close(call.args[0], actor_input)

    def test_dense_actions_and_td_backup_use_the_correct_encoders(self):
        policy = make_policy(res_scale=0.5)
        enc, target = policy.encoder, policy.encoder_target
        # A uniform shift would cancel in LayerNorm. Distinguish every target
        # projection and Q from its online counterpart with nonuniform noise.
        with torch.no_grad():
            for module in (target, policy.q_targets):
                for param in module.parameters():
                    param.add_(torch.randn_like(param) * 0.1)
        for success in (True, False):
            batch = dense_batch(success)
            obs, next_obs = batch.observations, batch.next_observations
            executed = torch.tensor([[3, 4, 5, 6, 7], [4, 5, 6, 7, 8],
                                     [6, 7, 8, 8, 8], [8, 8, 8, 8, 8]], dtype=torch.float32)
            self.assertEqual(batch.rewards.flatten().tolist(), [0, 1/16, 1/4, 1] if success else [0] * 4)
            self.assertEqual(batch.dones.flatten().tolist(), [0, 1, 1, 1])
            torch.testing.assert_close(next_obs[:, -6] * 54, torch.tensor([42., 48., 48., 48.]))
            with torch.no_grad():
                zs = enc.state(obs)
                zsa = enc.joint(torch.cat([zs, enc.action(executed)], -1))
                current = policy.qs(zsa, obs[:, 9:11])
                next_zs = target.state(next_obs)
                self.assertFalse(torch.allclose(next_zs, enc.state(next_obs)))
                lang, base = next_obs[:, 9:11], batch.actions[:, 10:]
                torch.manual_seed(11)
                residual = policy.actor.get_action(torch.cat([next_zs, lang, base], -1))['sample']
                za = target.action(base + 0.5 * residual)
                next_zsa = target.joint(torch.cat([next_zs, za], -1))
                backup = policy.q_targets(next_zsa, lang).min(dim=0).values
                expected = batch.rewards + (1 - batch.dones) * batch.discounts * backup
            torch.manual_seed(11)
            loss, info = policy.compute_critic_loss(batch)
            torch.testing.assert_close(info['q_target'], expected.mean())
            torch.testing.assert_close(loss, ((current - expected) ** 2).mean(dim=1).sum())

    def test_td_actor_alpha_gradient_isolation_and_ema(self):
        policy = make_policy()
        batch = dense_batch()
        opts = policy.get_optimizer(1e-3, 1e-3)
        online = set(policy.qs.parameters()) | set(policy.encoder.parameters())
        self.assertEqual(set(opts['q_optimizer'].param_groups[0]['params']), online)
        pairs = [(policy.encoder, policy.encoder_target), (policy.qs, policy.q_targets)]
        for model, target in pairs:
            torch.testing.assert_close(model.state_dict(), target.state_dict())
            self.assertFalse(any(p.requires_grad for p in target.parameters()))

        def step(loss, optimizer, expected):
            policy.zero_grad(set_to_none=True)
            before = {name: p.detach().clone() for name, p in policy.named_parameters()}
            loss.backward()
            gradients = {name for name, p in policy.named_parameters() if p.grad is not None}
            self.assertTrue(all(name.startswith(expected) for name in gradients))
            optimizer.step()
            changed = {name for name, p in policy.named_parameters() if not torch.equal(before[name], p)}
            self.assertTrue(changed <= gradients)
            for prefix in expected:
                self.assertTrue(any(name.startswith(prefix) for name in changed), prefix)

        before = {p: p.detach().clone() for _, target in pairs for p in target.parameters()}
        step(policy.compute_critic_loss(batch)[0], opts['q_optimizer'],
             ('encoder.state.', 'encoder.action.', 'encoder.joint.', 'qs.'))
        policy.target_update()
        for model, target in pairs:
            for p, t in zip(model.parameters(), target.parameters()):
                torch.testing.assert_close(t, before[t] * 0.75 + p * 0.25)

        # Remove entropy so only Q -> F -> Ea -> executed action can move the actor.
        policy.auto_alpha = False
        policy.init_alpha = 0.
        step(policy.compute_actor_loss(batch)[0], opts['actor_optimizer'], ('actor.',))
        self.assertTrue(all(p.requires_grad for p in online))
        policy.auto_alpha = True
        step(policy.compute_alpha_loss(batch), opts['alpha_optimizer'], ('log_alpha',))

    def test_workspace_clips_encoder_with_q_and_respects_target_frequency(self):
        cfg = OmegaConf.create(dict(training=dict(
            seed=42, debug=True, batch_size=4, target_freq=2, policy_freq=1,
            max_grad_norm=0.001, tqdm_interval_sec=1)))
        ws = TrainOnlineResRLKitchenWorkspace(cfg)
        policy = ws.res_policy = make_policy()
        for key, optimizer in policy.get_optimizer(1e-3, 1e-3).items():
            setattr(ws, key, optimizer)
        replay = Mock()
        replay.sample.return_value = dense_batch()
        before = [p.detach().clone() for p in policy.encoder_target.parameters()]
        for update in (1, 2):
            metrics = ws._update(replay, update)
            self.assertGreater(metrics['loss/q_grad_norm'], cfg.training.max_grad_norm)
            grads = torch.cat([p.grad.flatten() for p in policy.critic_parameters()])
            torch.testing.assert_close(grads.norm(), torch.tensor(cfg.training.max_grad_norm))
            for old, online, target in zip(before, policy.encoder.parameters(), policy.encoder_target.parameters()):
                expected = old if update == 1 else old * (1 - policy.tau) + online * policy.tau
                torch.testing.assert_close(target, expected)
