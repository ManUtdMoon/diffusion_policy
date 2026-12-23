import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

from zprl.buffer.dense_episode_replay_buffer import ResRLDenseEpisodeReplayBuffer
from zprl.policy.residue_policy import ResiduePolicy
from zprl.workspace.train_online_resrl_kitchen_workspace import TrainOnlineResRLKitchenWorkspace


def make_policy(mode='td', **kwargs):
    # Two frames of [vision (3), language (2), qpos (1)], five scalar actions.
    representation = dict(mode=mode, zs_dim=8, za_dim=4,
                          n_obs_steps=2, lang_dim=2, qpos_dim=1)
    return ResiduePolicy(obs_dim=12, action_dim=5, hidden_dim=16, q_ent=False, tau=0.25,
                         representation=representation, **kwargs)


def dense_batch(success=True, *, with_metadata=False):
    replay = ResRLDenseEpisodeReplayBuffer(2, 5, 0.5, 'cpu', [2], buffer_size=9)
    last = np.arange(8) == 7
    steps = dict(obs_emb=np.arange(54, dtype=np.float32).reshape(9, 6) / 54,
                 base_actions=np.arange(1, 9, dtype=np.float32)[:, None] - 0.5,
                 res_actions=np.ones((8, 1), dtype=np.float32),
                 rewards=(last & success).astype(np.float32), terminated=last & success,
                 truncated=last & (not success), rtg=np.zeros(8))
    replay.add_episode(dict(steps=steps, task_id=2, episode_success=success))
    with patch('torch.randint', return_value=torch.tensor([2, 3, 5, 7])):
        if with_metadata:
            return replay.sample_with_metadata(4)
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
            make_policy('predict_multi')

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
        for mode in ('td', 'predict'):
            with self.subTest(mode=mode):
                self._check_gradient_isolation(mode)

    def _check_gradient_isolation(self, mode):
        policy = make_policy(mode)
        batch, metadata = dense_batch(with_metadata=True)
        opts = policy.get_optimizer(1e-3, 1e-3)
        qs, enc = set(policy.qs.parameters()), set(policy.encoder.parameters())
        self.assertEqual(set(opts['q_optimizer'].param_groups[0]['params']), qs | enc if mode == 'td' else qs)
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
        encoder_names = ('encoder.state.', 'encoder.action.', 'encoder.joint.')
        if mode == 'predict':
            heads = set(policy.dynamics_head.parameters()) | set(policy.reward_head.parameters())
            self.assertEqual(set(opts['encoder_optimizer'].param_groups[0]['params']), enc | heads)
            dyn, reward, _ = policy.compute_encoder_losses(batch, metadata['success'])
            step(dyn.mean() + reward.mean(), opts['encoder_optimizer'],
                 encoder_names + ('dynamics_head.', 'reward_head.'))
            step(policy.compute_critic_loss(batch)[0], opts['q_optimizer'], ('qs.',))
        else:
            self.assertNotIn('encoder_optimizer', opts)
            step(policy.compute_critic_loss(batch)[0], opts['q_optimizer'], encoder_names + ('qs.',))
        policy.target_update()
        for model, target in pairs:
            for p, t in zip(model.parameters(), target.parameters()):
                torch.testing.assert_close(t, before[t] * 0.75 + p * 0.25)

        # Remove entropy so only Q -> F -> Ea -> executed action can move the actor.
        policy.auto_alpha = False
        policy.init_alpha = 0.
        step(policy.compute_actor_loss(batch)[0], opts['actor_optimizer'], ('actor.',))
        self.assertTrue(all(p.requires_grad for p in qs | enc))
        policy.auto_alpha = True
        step(policy.compute_alpha_loss(batch), opts['alpha_optimizer'], ('log_alpha',))

    def test_prediction_uses_executed_actions_and_real_target_frame(self):
        policy = make_policy('predict', res_scale=0.5)
        batch, meta = dense_batch(with_metadata=True)
        torch.testing.assert_close(batch, dense_batch())
        self.assertEqual(meta['success'].tolist(), [False, True, True, True])
        self.assertEqual(meta['valid_steps'].tolist(), [5, 5, 3, 1])
        with torch.no_grad():
            policy.encoder_target.state[0].weight[0].add_(1.)
            expected_actions = torch.tensor([[3., 4, 5, 6, 7], [4., 5, 6, 7, 8],
                                             [6., 7, 8, 8, 8], [8., 8, 8, 8, 8]])
            zs = policy.encoder.state(batch.observations)
            zsa = policy.encoder.encode_state_action(zs, expected_actions)
            target = policy.encoder_target.state(batch.next_observations)
            self.assertFalse(torch.allclose(target, policy.encoder.state(batch.next_observations)))
            expected_dyn = (policy.dynamics_head(zsa) - target).square().mean(-1)
            expected_logits = policy.reward_head(zsa).flatten()
            expected_reward = nn.BCEWithLogitsLoss(reduction='none')(expected_logits, meta['success'].float())
        dyn, reward, logits = policy.compute_encoder_losses(batch, meta['success'])
        torch.testing.assert_close((dyn, reward, logits), (expected_dyn, expected_reward, expected_logits))
        for error in (dyn, reward):
            for group in (error[:2], error[2:]):
                grad, = torch.autograd.grad(group.mean(), policy.encoder.action[0].weight, retain_graph=True)
                self.assertGreater(grad.norm().item(), 0)

    def _prediction_workspace(self, encoder_freq=1, policy_freq=1):
        cfg = OmegaConf.create(dict(n_action_steps=5, training=dict(
            seed=42, debug=True, batch_size=4, target_freq=1, policy_freq=policy_freq, encoder_freq=encoder_freq,
            max_grad_norm=0.001, tqdm_interval_sec=1)))
        ws = TrainOnlineResRLKitchenWorkspace(cfg)
        ws.res_policy = make_policy('predict')
        for key, optimizer in ws.res_policy.get_optimizer(1e-3, 1e-3).items():
            setattr(ws, key, optimizer)
        return ws

    def test_prediction_diagnostics_match_independent_gradients_and_do_not_change_step(self):
        ws, plain = self._prediction_workspace(), self._prediction_workspace()
        batch, meta = dense_batch(with_metadata=True)
        policy = ws.res_policy
        expected = {}
        for i, name in enumerate(('dyn', 'reward')):
            policy.zero_grad(set_to_none=True)
            policy.compute_encoder_losses(batch, meta['success'])[i].mean().backward()
            expected[name] = torch.cat([p.grad.flatten() for p in policy.encoder.parameters()]).norm()
        metrics = ws._update_encoder(batch, meta, log=True)
        for name, norm in expected.items():
            torch.testing.assert_close(metrics[f'loss/encoder_{name}_grad_norm'], norm)
        self.assertEqual(metrics['encoder/task-2_positive_count'], 3)
        self.assertEqual(metrics['encoder/full_count'], 2)
        self.assertEqual(metrics['encoder/padded_success_count'], 2)
        self.assertEqual(metrics['encoder/padded_failure_count'], 0)
        self.assertNotIn('encoder/padded_failure_score', metrics)
        self.assertEqual(plain._update_encoder(batch, meta, log=False), {})
        torch.testing.assert_close(policy.state_dict(), plain.res_policy.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(ws.encoder_optimizer.state_dict(), plain.encoder_optimizer.state_dict())

    def test_prediction_and_td_share_each_draw_and_reload_optimizer(self):
        ws = self._prediction_workspace()
        replay = Mock()
        replay.sample_with_metadata.side_effect = [dense_batch(s, with_metadata=True) for s in (True, False)]
        policy = ws.res_policy
        order = []
        for name in ('encoder', 'q', 'actor', 'alpha'):
            optimizer = getattr(ws, f'{name}_optimizer')
            optimizer.register_step_post_hook(lambda *args, key=name: order.append(key))
        update_targets = policy.target_update

        def record_ema():
            order.append('ema')
            update_targets()

        with patch.object(policy, 'compute_encoder_losses', wraps=policy.compute_encoder_losses) as predict, \
             patch.object(policy, 'compute_critic_loss', wraps=policy.compute_critic_loss) as td, \
             patch.object(policy, 'compute_actor_loss', wraps=policy.compute_actor_loss) as actor, \
             patch.object(policy, 'target_update', side_effect=record_ema), \
             patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as grad:
            metrics = ws._update(replay, 2)
        replay.sample.assert_not_called()
        self.assertEqual(order, ['encoder', 'q', 'actor', 'alpha', 'ema'] * 2)
        self.assertEqual(metrics['info/encoder_updates_this_round'], 2)
        self.assertEqual((replay.sample_with_metadata.call_count, predict.call_count, td.call_count), (2, 2, 2))
        for enc_call, td_call, actor_call in zip(predict.call_args_list, td.call_args_list, actor.call_args_list):
            self.assertIs(enc_call.args[0], td_call.args[0])
            self.assertIs(enc_call.args[0], actor_call.args[0])
        self.assertEqual(grad.call_count, 2)  # Only the final batch gets diagnostics.
        self.assertEqual(metrics['encoder/task-2_positive_count'], 0)
        self.assertAlmostEqual(metrics['loss/encoder_loss'],
                               metrics['loss/encoder_dyn_loss'] + metrics['loss/encoder_reward_loss'], places=6)
        with tempfile.TemporaryDirectory() as directory:
            ws._output_dir = directory
            path = ws.save_checkpoint(use_thread=False)
            restored = self._prediction_workspace()
            restored.load_checkpoint(path)
            self.assertEqual(restored.global_update, 2)
            torch.testing.assert_close(restored.res_policy.state_dict(), policy.state_dict())
            torch.testing.assert_close(restored.encoder_optimizer.state_dict(), ws.encoder_optimizer.state_dict())
            for p in restored.res_policy.prediction_parameters():
                self.assertEqual(restored.encoder_optimizer.state[p]['step'].item(), 2)

    def test_grouped_prediction_uses_global_q_steps_across_rounds_and_reload(self):
        # Deliberately delay the actor to distinguish the Q clock from the policy clock.
        ws = self._prediction_workspace(encoder_freq=250, policy_freq=2)
        replay = Mock()
        replay.sample_with_metadata.return_value = dense_batch(with_metadata=True)
        replay.sample.return_value = dense_batch(False)
        metrics = ws._update(replay, 1)
        self.assertEqual(metrics['info/encoder_updates_this_round'], 250)
        self.assertEqual(replay.sample_with_metadata.call_count, 250)
        self.assertEqual(replay.sample.call_count, 1)
        self.assertFalse(ws.actor_optimizer.state)
        with tempfile.TemporaryDirectory() as directory:
            ws._output_dir = directory
            path = ws.save_checkpoint(use_thread=False)
            restored = self._prediction_workspace(encoder_freq=250, policy_freq=2)
            restored.load_checkpoint(path)
        metrics = restored._update(replay, 250)
        self.assertEqual(metrics['info/encoder_updates_this_round'], 0)
        self.assertNotIn('loss/encoder_loss', metrics)
        torch.testing.assert_close(restored.res_policy.encoder.state_dict(), ws.res_policy.encoder.state_dict(),
                                   rtol=0, atol=0)
        self.assertEqual(replay.sample_with_metadata.call_count, 250)
        self.assertEqual(replay.sample.call_count, 250)
        self.assertEqual(next(iter(restored.actor_optimizer.state.values()))['step'].item(), 125)
        metrics = restored._update(replay, 251)
        self.assertEqual(metrics['info/encoder_updates_this_round'], 250)
        self.assertIn('loss/encoder_dyn_grad_norm', metrics)
        self.assertEqual(replay.sample_with_metadata.call_count, 500)
        self.assertEqual(replay.sample.call_count, 251)
        for p in restored.res_policy.prediction_parameters():
            self.assertEqual(restored.encoder_optimizer.state[p]['step'].item(), 500)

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
