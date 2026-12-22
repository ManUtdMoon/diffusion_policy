import torch
from torch import nn


def _mlp(input_dim, hidden_dim, output_dim, *output_layers):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim, elementwise_affine=False), nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim, elementwise_affine=False), nn.SiLU(),
        nn.Linear(hidden_dim, output_dim), *output_layers,
    )


class ResRLRepresentation(nn.Module):
    """Encode frozen BC features and normalized, executed action chunks."""

    def __init__(self, obs_dim, action_dim, hidden_dim, zs_dim, za_dim,
                 n_obs_steps, lang_dim, qpos_dim):
        super().__init__()
        if min(n_obs_steps, lang_dim, qpos_dim, zs_dim, za_dim) < 1:
            raise ValueError('Expected positive representation dimensions')
        frame_dim, remainder = divmod(obs_dim, n_obs_steps)
        # MultiImageObsEncoder concatenates [vision, lang_emb, robot_qpos] per frame.
        lang_start = frame_dim - qpos_dim - lang_dim
        if remainder or lang_start <= 0:
            raise ValueError('BC observation width does not match the per-frame feature layout')
        self.n_obs_steps = n_obs_steps
        self.lang_slice = slice(lang_start, lang_start + lang_dim)
        self.state = _mlp(obs_dim, hidden_dim, zs_dim,
                          nn.LayerNorm(zs_dim, elementwise_affine=False), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(action_dim, za_dim), nn.SiLU())
        self.joint = _mlp(zs_dim + za_dim, hidden_dim, zs_dim)

    def encode_state(self, obs):
        frames = obs.unflatten(-1, (self.n_obs_steps, -1))
        return self.state(obs), frames[:, -1, self.lang_slice]

    def encode_state_action(self, zs, action):
        return self.joint(torch.cat([zs, self.action(action)], dim=-1))
