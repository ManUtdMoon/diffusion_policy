"""Bounded dense replay with whole-episode FIFO eviction."""

from collections import deque
import random
from typing import NamedTuple
from typing_extensions import NotRequired, TypedDict

import numpy as np
import torch
from stable_baselines3.common.type_aliases import ReplayBufferSamples


class EpisodeSteps(TypedDict):
    obs_emb: np.ndarray     # [L+1, E], frozen BC encodings including the frame before autoreset
    actions: np.ndarray     # [L, A], normalized nominal actions
    rewards: np.ndarray     # [L], one task reward per real control step
    terminated: np.ndarray  # [L], bool
    truncated: np.ndarray   # [L], bool
    rtg: np.ndarray         # [L], discounted to episode end
    discounts: NotRequired[np.ndarray]  # [L], optional discount per variable-duration decision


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
    discounts: torch.Tensor     # [B], stored decision discount or gamma ** valid_steps
    dones: torch.Tensor         # [B], bool; only true termination masks the bootstrap
    terminated: torch.Tensor    # [B], bool at window end
    truncated: torch.Tensor     # [B], bool at window end
    rtg: torch.Tensor           # [B], return from window start
    success: NotRequired[torch.Tensor]  # [B], any raw reward of 1 in the real window
    task_id: NotRequired[torch.Tensor]  # [B], global task IDs from the sampled buckets


class EpisodeIndex(NamedTuple):
    """Metadata shared by the global FIFO and per-task queues; start is absolute."""
    task_id: int
    start: int
    length: int


class DenseEpisodeReplayBuffer:
    def __init__(self, n_obs_steps: int, n_action_steps: int, gamma: float,
                 device: torch.device, buffer_size: int = 500_000):
        """Keep at most buffer_size slots (L+1 per episode) resident on the training device."""
        if buffer_size < 2:
            raise ValueError('buffer_size must be at least 2')
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.gamma = gamma
        self.device = torch.device(device)
        self.buffer_size = buffer_size
        self.episodes = deque()
        self.task_episodes = {}
        self.task_num_steps = {}
        self.num_steps = 0
        self.num_slots = 0
        self.pos = 0
        self.step_pos = 0
        self.step_slots = torch.empty(self.buffer_size, dtype=torch.int64, device=self.device)
        self.data = None

    def size(self):
        return self.num_steps

    @property
    def episode_lengths(self):
        return tuple(episode.length for episode in self.episodes)

    def add_episode(self, episode: DenseEpisode) -> None:
        """Copy a complete episode, evicting oldest whole episodes to make room."""
        length = len(episode['steps']['rewards'])
        span = length + 1
        if not (0 < length and span <= self.buffer_size):
            raise ValueError('Episode length must be at least 1 and length + 1 <= buffer_size')
        entry = EpisodeIndex(task_id=int(episode['task_id']), start=self.pos, length=length)
        steps = {}
        has_discounts = 'discounts' in episode['steps']
        if self.data is not None and has_discounts != ('discounts' in self.data):
            raise ValueError('Episode discount format changed')
        for key in EpisodeSteps.__annotations__:
            if key == 'discounts' and not has_discounts:
                continue
            value = np.asarray(episode['steps'][key])
            if key == 'discounts' and (self.n_action_steps != 1 or value.shape != (length,)):
                raise ValueError('Decision discounts require one scalar per single-decision window')
            expected_len = span if key == 'obs_emb' else length
            if len(value) != expected_len:
                raise ValueError(f'Unaligned episode field: {key}')
            if self.data is not None and value.shape[1:] != self.data[key].shape[1:]:
                raise ValueError(f'Episode field shape changed: {key}')
            value = torch.from_numpy(value)
            steps[key] = (value.float() if value.is_floating_point() else value).to(self.device)
        if self.data is None:
            self.data = {key: torch.empty((self.buffer_size,) + value.shape[1:],
                                          dtype=value.dtype, device=self.device)
                         for key, value in steps.items()}
            self.data['start'] = torch.empty(self.buffer_size, dtype=torch.int64, device=self.device)
            self.data['end'] = torch.empty(self.buffer_size, dtype=torch.int64, device=self.device)
        while self.num_slots + span > self.buffer_size:
            oldest = self.episodes.popleft()
            self.num_steps -= oldest.length
            self.num_slots -= oldest.length + 1
            self.task_episodes[oldest.task_id].popleft()
            self.task_num_steps[oldest.task_id] -= oldest.length
            if not self.task_episodes[oldest.task_id]:
                del self.task_episodes[oldest.task_id]
                del self.task_num_steps[oldest.task_id]
        slot_indices = torch.arange(self.pos, self.pos + span, device=self.device) % self.buffer_size
        real_slots, term_slot = slot_indices[:-1], slot_indices[-1]
        self.data['obs_emb'][slot_indices] = steps['obs_emb']
        for key, value in steps.items():
            if key == 'obs_emb':
                continue
            self.data[key][real_slots] = value
            self.data[key][term_slot] = (
                float('nan') if value.is_floating_point() else (False if value.dtype == torch.bool else -1))
        # Absolute indices keep histories and windows valid across ring wraparound.
        self.data['start'][real_slots] = self.pos
        self.data['end'][real_slots] = self.pos + length
        self.data['start'][term_slot] = -1
        self.data['end'][term_slot] = -1
        step_indices = torch.arange(self.step_pos, self.step_pos + length, device=self.device) % self.buffer_size
        self.step_slots[step_indices] = torch.arange(self.pos, self.pos + length, device=self.device)
        self.pos += span
        self.num_slots += span
        self.step_pos += length
        self.num_steps += length
        self.episodes.append(entry)
        self.task_episodes.setdefault(entry.task_id, deque()).append(entry)
        self.task_num_steps[entry.task_id] = self.task_num_steps.get(entry.task_id, 0) + length

    def sample(self, batch_size: int, *, with_success=False) -> DenseBatch:
        """Sample real control-step starts uniformly with replacement, within episode boundaries."""
        indices = self._sample_indices(batch_size)
        if with_success:
            return self._get_samples(indices, with_success=True)
        return self._get_samples(indices)

    def _sample_indices(self, batch_size: int) -> torch.Tensor:
        """Override for task-weighted sampling; return absolute int64 starts on self.device.

        Live episodes are indexed by task_episodes, with counts in task_num_steps.
        Every returned start must belong to [episode.start, episode.start + episode.length).
        """
        u = torch.randint(self.num_steps, (batch_size,), device=self.device) + self.step_pos - self.num_steps
        return self.step_slots[u % self.buffer_size]

    def _get_samples(self, t: torch.Tensor, *, with_success=False) -> DenseBatch:
        """Build windows from absolute starts; override for other return horizons.

        data['start'] and data['end'] delimit the containing episode's real steps
        in absolute slots, while slot `end` holds its terminal observation.
        """
        d = self.data
        slots = t % self.buffer_size
        start, end = d['start'][slots, None], d['end'][slots, None]

        # Real window [t, t+valid); indices past the episode repeat its final step.
        offsets = torch.arange(self.n_action_steps, device=self.device)
        idx = torch.maximum(t[:, None], torch.minimum(t[:, None] + offsets, end - 1))
        last = idx[:, -1]
        valid = last - t + 1
        mask = offsets < valid[:, None]
        discount = self.gamma ** offsets * mask
        raw_rewards = d['rewards'][idx % self.buffer_size]
        rewards = (raw_rewards * discount).sum(1)

        # Frame histories, left-padded with the episode's first frame; slot `end` holds e_L.
        lags = torch.arange(self.n_obs_steps - 1, -1, -1, device=self.device)
        obs_idx = torch.maximum(t[:, None] - lags, start) % self.buffer_size
        next_obs_idx = torch.maximum(last[:, None] + 1 - lags, start) % self.buffer_size
        last_slots = last % self.buffer_size
        terminated = d['terminated'][last_slots]
        truncated = d['truncated'][last_slots]

        batch = dict(
            obs_emb=d['obs_emb'][obs_idx].flatten(1),
            next_obs_emb=d['obs_emb'][next_obs_idx].flatten(1),
            actions=d['actions'][idx % self.buffer_size], valid_steps=valid, rewards=rewards,
            discounts=d['discounts'][slots] if 'discounts' in d else self.gamma ** valid.to(rewards.dtype),
            dones=terminated.bool(),
            terminated=terminated, truncated=truncated,
            rtg=d['rtg'][slots])
        if with_success:
            batch['success'] = ((raw_rewards == 1) & mask).any(dim=1)
        return batch


class TaskBucketDenseEpisodeReplayBuffer:
    """Split the slot budget across tasks, each with its own whole-episode FIFO."""

    def __init__(self, n_obs_steps: int, n_action_steps: int, gamma: float,
                 device: torch.device, task_ids, buffer_size: int = 500_000):
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError('Expected a nonempty sequence of unique task IDs')
        slots, extra = divmod(buffer_size, len(task_ids))
        if slots < 2:
            raise ValueError('buffer_size must allow at least two slots per task')
        self.buckets = {
            task_id: DenseEpisodeReplayBuffer(n_obs_steps, n_action_steps, gamma, device,
                                              buffer_size=slots + (i < extra))
            for i, task_id in enumerate(task_ids)
        }

    def size(self):
        return sum(bucket.size() for bucket in self.buckets.values())

    def add_episode(self, episode: DenseEpisode) -> None:
        self.buckets[episode['task_id']].add_episode(episode)

    def sample(self, batch_size: int, *, with_metadata=False) -> DenseBatch:
        """Split the batch evenly among nonempty buckets; draw uniform starts within each."""
        buckets = [(task_id, bucket) for task_id, bucket in self.buckets.items() if bucket.size()]
        if not buckets or batch_size < 1:
            raise ValueError('Sampling requires a completed episode and a positive batch size')
        per_task, extra = divmod(batch_size, len(buckets))
        counts = [per_task] * len(buckets)
        for i in random.sample(range(len(buckets)), extra):
            counts[i] += 1
        batches = []
        for (task_id, bucket), count in zip(buckets, counts):
            if not count:
                continue
            batch = bucket.sample(count, with_success=with_metadata)
            if with_metadata:
                batch['task_id'] = torch.full_like(batch['valid_steps'], task_id)
            batches.append(batch)
        if len(batches) == 1:
            return batches[0]
        return {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}


class ResRLDenseEpisodeReplayBuffer:
    """Sample aligned residual, BC and next BC windows from task-balanced replay."""

    def __init__(self, n_obs_steps, n_action_steps, gamma, device, task_ids, buffer_size=500_000):
        self.n_action_steps = n_action_steps
        self.storage = TaskBucketDenseEpisodeReplayBuffer(
            n_obs_steps, n_action_steps, gamma, device, task_ids, buffer_size)

    def size(self):
        return self.storage.size()

    def add_episode(self, episode):
        steps = episode['steps']
        base = steps['base_actions']
        residual = steps['res_actions']
        length = len(steps['rewards'])
        if not length or base.ndim != 2 or len(base) != length or residual.shape != base.shape:
            raise ValueError('Expected one aligned BC action and residual per control step')

        # Shifting by H within the episode lets the same dense gather produce
        # both [t, t+H) and [t+H, t+2H), including padding at the final action.
        next_base = base[np.minimum(np.arange(length) + self.n_action_steps, length - 1)]
        actions = np.concatenate([residual, base, next_base], axis=-1)
        self.storage.add_episode(dict(episode, steps=dict(steps, actions=actions)))

    def sample(self, batch_size) -> ReplayBufferSamples:
        return self._as_samples(self.storage.sample(batch_size))

    def sample_with_metadata(self, batch_size):
        """Return one aligned draw for both prediction and RL updates."""
        batch = self.storage.sample(batch_size, with_metadata=True)
        metadata = {key: batch[key] for key in ('task_id', 'valid_steps', 'success')}
        return self._as_samples(batch), metadata

    @staticmethod
    def _as_samples(batch):
        # ResiduePolicy expects three contiguous, time-major flattened chunks.
        actions = torch.cat([chunk.flatten(1) for chunk in batch['actions'].chunk(3, dim=-1)], dim=1)
        # There is no collected BC plan beyond the Kitchen time limit.
        dones = batch['terminated'] | batch['truncated']
        return ReplayBufferSamples(
            observations=batch['obs_emb'], actions=actions,
            next_observations=batch['next_obs_emb'], dones=dones.float().unsqueeze(1),
            rewards=batch['rewards'].unsqueeze(1), discounts=batch['discounts'].unsqueeze(1))
