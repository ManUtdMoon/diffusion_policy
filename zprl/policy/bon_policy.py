import torch
import torch.nn as nn
import torch.nn.functional as F

from zprl.model.common.shape_util import assert_shape
from zprl.model.online import BatchedSoftQNet


class BoNCritic(nn.Module):
    """Train and checkpoint Q on encoded observations and normalized chunks."""

    def __init__(self, obs_dim, action_dim, n_action_steps, value_method='mc',
                 hidden_dim=256, num_qs=2):
        super().__init__()
        if value_method != 'mc':
            raise ValueError(f'Unsupported BoN value method: {value_method}')
        if type(num_qs) is not int or num_qs < 1:
            raise ValueError('num_qs must be a positive integer')
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.q = BatchedSoftQNet(self.obs_dim, self.n_action_steps * self.action_dim,
                                 num_qs=num_qs, hidden_dim=hidden_dim)
        nn.init.zeros_(self.q.net[-1].weight)
        nn.init.zeros_(self.q.net[-1].bias)

    def forward(self, obs_emb, naction):
        assert_shape(obs_emb, (None, self.obs_dim), 'obs_emb')
        assert_shape(naction, (obs_emb.shape[0], self.n_action_steps, self.action_dim), 'naction')
        return self.q(obs_emb, naction.flatten(start_dim=-2)).squeeze(-1)

    def get_optimizer(self, q_lr):
        return {'q_optimizer': torch.optim.Adam(self.q.parameters(), lr=q_lr)}

    def compute_critic_loss(self, batch):
        """Regress executed, normalized chunks [B,H,A] on control-step RTG."""
        obs_emb = batch['obs_emb'].detach()
        q = self(obs_emb, batch['actions'].detach())
        rtg = batch['rtg'].detach().to(q)
        if rtg.ndim == 2:
            rtg = rtg.squeeze(-1)
        assert_shape(rtg, (obs_emb.shape[0],), 'rtg')
        loss = F.mse_loss(q, rtg.expand_as(q))
        return loss, dict(q_predicted=q.detach().mean(), q_target=rtg.mean())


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
