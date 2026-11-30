"""Interface for dense control-step replay from completed Kitchen episodes."""

from typing import TypedDict

import numpy as np
import torch


class EpisodeSteps(TypedDict):
    obs_emb: np.ndarray       # [L, E], one frozen BC encoding per frame
    next_obs_emb: np.ndarray  # [L, E], including the frame before autoreset
    actions: np.ndarray       # [L, A], normalized nominal actions
    rewards: np.ndarray       # [L], one task reward per real control step
    terminated: np.ndarray    # [L], bool
    truncated: np.ndarray     # [L], bool
    rtg: np.ndarray           # [L], discounted to episode end


class DenseEpisode(TypedDict):
    task_id: int
    episode_success: bool
    steps: EpisodeSteps


class DenseBatch(TypedDict):
    obs_emb: torch.Tensor       # [B, To*E], left-pad history with the first frame
    next_obs_emb: torch.Tensor  # [B, To*E], at the end of the real window
    actions: torch.Tensor       # [B, H, A], right-pad with the final real action
    valid_steps: torch.Tensor   # [B], real length of each window
    rewards: torch.Tensor       # [B], discounted sum over valid steps
    terminated: torch.Tensor    # [B], bool at window end
    truncated: torch.Tensor     # [B], bool at window end
    rtg: torch.Tensor           # [B], return from window start


class DenseEpisodeReplayBuffer:
    def __init__(self, n_obs_steps: int, n_action_steps: int, gamma: float, device: torch.device):
        """Keep all completed episodes for this run; sample tensors on device."""
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.gamma = gamma
        self.device = torch.device(device)
        self.episodes = []
        self.data = None

    def add_episode(self, episode: DenseEpisode) -> None:
        """Accept ownership of aligned, nonempty CPU arrays ending in success or timeout."""
        self.episodes.append(episode)
        self.data = None

    def _build(self):
        # Collection and updates alternate, so concatenate once per update round.
        data = {}
        for key in EpisodeSteps.__annotations__:
            value = torch.from_numpy(np.concatenate([ep['steps'][key] for ep in self.episodes]))
            data[key] = (value.float() if value.is_floating_point() else value).to(self.device)
        lengths = torch.tensor([len(ep['steps']['rewards']) for ep in self.episodes], device=self.device)
        ends = lengths.cumsum(0)
        data['start'] = (ends - lengths).repeat_interleave(lengths)
        data['end'] = ends.repeat_interleave(lengths)
        return data

    def sample(self, batch_size: int) -> DenseBatch:
        """Sample real control-step starts uniformly with replacement, within episode boundaries."""
        if self.data is None:
            self.data = self._build()
        d = self.data
        t = torch.randint(len(d['rewards']), (batch_size,), device=self.device)
        start, end = d['start'][t, None], d['end'][t, None]

        # Real window [t, t+valid); indices past the episode repeat its final step.
        offsets = torch.arange(self.n_action_steps, device=self.device)
        idx = torch.minimum(t[:, None] + offsets, end - 1)
        last = idx[:, -1]
        valid = last - t + 1
        discount = self.gamma ** offsets * (offsets < valid[:, None])
        rewards = (d['rewards'][idx] * discount).sum(1)

        # Frame histories, left-padded with the episode's first frame.
        # History frames before the next frame e_{last+1} are obs_emb[last+1-k].
        lags = torch.arange(self.n_obs_steps - 1, -1, -1, device=self.device)
        obs_emb = d['obs_emb'][torch.maximum(t[:, None] - lags, start)]
        prev = d['obs_emb'][torch.maximum(last[:, None] + 1 - lags[:-1], start)]
        next_obs_emb = torch.cat([prev, d['next_obs_emb'][last, None]], dim=1)

        return dict(
            obs_emb=obs_emb.flatten(1), next_obs_emb=next_obs_emb.flatten(1),
            actions=d['actions'][idx], valid_steps=valid, rewards=rewards,
            terminated=d['terminated'][last], truncated=d['truncated'][last], rtg=d['rtg'][t])
