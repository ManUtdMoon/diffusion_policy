import unittest

import numpy as np
import torch

from zprl.common.dense_episode_replay_buffer import DenseEpisodeReplayBuffer


def make_episode(offset, length, success):
    # Frame e_i is encoded as offset + i, action a_i as -(offset + i).
    frames = offset + np.arange(length + 1, dtype=np.float32)[:, None]
    rewards = np.zeros(length)
    rewards[-1] = float(success)
    ends = np.arange(length) == length - 1
    return dict(task_id=1, episode_success=success, steps=dict(
        obs_emb=frames[:-1], next_obs_emb=frames[1:], actions=-frames[:-1],
        rewards=rewards, terminated=ends & success, truncated=ends & (not success),
        rtg=np.full(length, float(success), dtype=np.float32)))


class DenseReplayTest(unittest.TestCase):
    def test_windows_match_hand_computed_rows(self):
        gamma, H, To = 0.5, 5, 2
        replay = DenseEpisodeReplayBuffer(To, H, gamma, 'cpu')
        replay.add_episode(make_episode(0, 7, True))
        replay.add_episode(make_episode(100, 2, False))
        batch = replay.sample(4096)

        # Every global start is drawn, so each row identifies its episode and t.
        firsts = batch['obs_emb'][:, -1]
        self.assertEqual(len(firsts.unique()), 9)
        for row, first in enumerate(firsts.tolist()):
            offset, L = (0, 7) if first < 100 else (100, 2)
            t = int(first) - offset
            d = min(H, L - t)
            last = t + d - 1
            expected_actions = [-(offset + min(t + j, L - 1)) for j in range(H)]
            np.testing.assert_array_equal(batch['actions'][row, :, 0], expected_actions)
            self.assertEqual(batch['valid_steps'][row], d)
            np.testing.assert_array_equal(batch['obs_emb'][row], [offset + max(t - 1, 0), offset + t])
            np.testing.assert_array_equal(batch['next_obs_emb'][row], [offset + last, offset + last + 1])
            success = offset == 0
            reward = gamma ** (L - 1 - t) if success and last == L - 1 else 0.
            self.assertAlmostEqual(batch['rewards'][row].item(), reward)
            self.assertEqual(batch['terminated'][row].item(), success and last == L - 1)
            self.assertEqual(batch['truncated'][row].item(), (not success) and last == L - 1)
            self.assertEqual(batch['rtg'][row].item(), float(success))

    def test_single_frame_shapes_and_rebuild_after_add(self):
        replay = DenseEpisodeReplayBuffer(1, 5, 1.0, 'cpu')
        replay.add_episode(make_episode(0, 3, True))
        batch = replay.sample(8)
        self.assertEqual(batch['obs_emb'].shape, (8, 1))
        self.assertEqual(batch['next_obs_emb'].shape, (8, 1))
        self.assertEqual(batch['actions'].shape, (8, 5, 1))
        self.assertEqual(batch['rewards'].dtype, torch.float32)
        replay.add_episode(make_episode(100, 2, False))
        self.assertTrue((replay.sample(512)['obs_emb'] >= 100).any())


if __name__ == '__main__':
    unittest.main()
