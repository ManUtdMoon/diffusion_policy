import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from zprl.model.common.shape_util import assert_shape
from zprl.model.online import BatchedSoftQNet, ValueNet


class BoNCritic(nn.Module):
    """Score action chunks with MC or IQL-trained Q networks."""

    def __init__(self, obs_dim, action_dim, n_action_steps, value_method='mc',
                 hidden_dim=256, num_qs=2, single_gamma=None, expectile=0.75,
                 target_update_rate=0.005):
        # Older Hydra checkpoint configs pass single_gamma. Replay now supplies discounts.
        super().__init__()
        if value_method not in ('mc', 'iql'):
            raise ValueError(f'Unsupported BoN value method: {value_method}')
        if type(num_qs) is not int or num_qs < 1:
            raise ValueError('num_qs must be a positive integer')
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.value_method = value_method
        self.q = BatchedSoftQNet(self.obs_dim, self.n_action_steps * self.action_dim,
                                 num_qs=num_qs, hidden_dim=hidden_dim)
        nn.init.zeros_(self.q.net[-1].weight)
        nn.init.zeros_(self.q.net[-1].bias)
        if value_method == 'iql':
            self.expectile = expectile
            self.target_update_rate = target_update_rate
            self.target_q = copy.deepcopy(self.q).requires_grad_(False)
            self.v = ValueNet(obs_dim, action_dim, hidden_dim, input_type='obs')
            nn.init.zeros_(self.v.net[-1].weight)

    def forward(self, obs_emb, naction):
        assert_shape(obs_emb, (None, self.obs_dim), 'obs_emb')
        assert_shape(naction, (obs_emb.shape[0], self.n_action_steps, self.action_dim), 'naction')
        return self.q(obs_emb, naction.flatten(start_dim=-2)).squeeze(-1)

    def get_optimizer(self, q_lr):
        optimizers = {'q_optimizer': torch.optim.Adam(self.q.parameters(), lr=q_lr)}
        if self.value_method == 'iql':
            optimizers['v_optimizer'] = torch.optim.Adam(self.v.parameters(), lr=q_lr)
        return optimizers

    def compute_value_loss(self, batch):
        obs_emb = batch['obs_emb'].detach()
        with torch.no_grad():
            target = self.target_q(obs_emb, batch['actions'].flatten(1)).amin(dim=0).squeeze(-1)
        v = self.v(obs_emb).squeeze(-1)
        diff = target - v
        weight = torch.where(diff > 0, self.expectile, 1 - self.expectile)
        return (weight * diff.square()).mean(), dict(v_predicted=v.detach().mean(), v_target=target.mean())

    def compute_critic_loss(self, batch):
        """Fit executed chunks to MC returns or a one-chunk IQL backup."""
        obs_emb = batch['obs_emb'].detach()
        q = self(obs_emb, batch['actions'].detach())
        with torch.no_grad():
            if self.value_method == 'mc':
                target = batch['rtg'].detach().to(q)
                if target.ndim == 2:
                    target = target.squeeze(-1)
            else:
                next_v = self.v(batch['next_obs_emb']).squeeze(-1)
                target = batch['rewards'] + batch['discounts'] * next_v.masked_fill(batch['dones'], 0)
        assert_shape(target, (obs_emb.shape[0],), 'q_target')
        loss = F.mse_loss(q, target.expand_as(q))
        return loss, dict(q_predicted=q.detach().mean(), q_target=target.mean())

    @torch.no_grad()
    def update_target_q(self):
        for target, online in zip(self.target_q.parameters(), self.q.parameters()):
            target.lerp_(online, self.target_update_rate)


class BoNPolicy:
    """Combine a separately loaded BC and critic for collection and evaluation."""

    def __init__(self, base_policy, critic: BoNCritic, num_candidates=8):
        if type(num_candidates) is not int or num_candidates < 1:
            raise ValueError('num_candidates must be a positive integer')
        self.base_policy = base_policy.requires_grad_(False).eval()
        self.critic = critic
        self.num_candidates = num_candidates
        self.n_obs_steps = base_policy.n_obs_steps
        self.n_action_steps = base_policy.n_action_steps

    @property
    def device(self):
        return self.base_policy.device

    @property
    def dtype(self):
        return self.base_policy.dtype

    def train(self, mode=True):
        self.critic.train(mode)
        self.base_policy.eval()
        return self

    def eval(self):
        return self.train(False)

    def reset(self):
        self.base_policy.reset()

    @torch.no_grad()
    def predict_action(self, obs_dict):
        obs = {key: value[:, :self.n_obs_steps] for key, value in obs_dict.items()}
        obs_emb = self.base_policy.encode_obs(obs)
        candidates = self.base_policy.conditional_predict_k(obs_emb, self.num_candidates)
        candidate_obs = obs_emb[:, None, :].expand(-1, self.num_candidates, -1)
        q_values = self.critic(candidate_obs.flatten(0, 1), candidates['naction'].flatten(0, 1))
        scores = q_values.amin(dim=0).reshape(obs_emb.shape[0], self.num_candidates)
        best = scores.argmax(dim=1)
        rows = torch.arange(len(best), device=best.device)
        return dict(action=candidates['action'][rows, best],
                    naction=candidates['naction'][rows, best],
                    selected_index=best, q=scores[rows, best])
