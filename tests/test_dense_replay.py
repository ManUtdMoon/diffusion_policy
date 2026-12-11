import unittest
from unittest.mock import patch

import numpy as np
import torch

from zprl.buffer.dense_episode_replay_buffer import DenseEpisodeReplayBuffer, TaskBucketDenseEpisodeReplayBuffer


def make_episode(offset, length, success, task_id=1):
    # Frame e_i is encoded as offset + i, action a_i as -(offset + i).
    frames = offset + np.arange(length + 1, dtype=np.float32)[:, None]
    rewards = np.zeros(length)
    rewards[-1] = float(success)
    ends = np.arange(length) == length - 1
    return dict(task_id=task_id, episode_success=success, steps=dict(
        obs_emb=frames, actions=-frames[:-1],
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
            self.assertEqual(batch['discounts'][row].item(), gamma ** d)
            self.assertEqual(batch['dones'][row].item(), success and last == L - 1)
            self.assertEqual(batch['terminated'][row].item(), success and last == L - 1)
            self.assertEqual(batch['truncated'][row].item(), (not success) and last == L - 1)
            self.assertEqual(batch['rtg'][row].item(), float(success))

    def test_single_frame_shapes_and_incremental_add(self):
        replay = DenseEpisodeReplayBuffer(1, 5, 1.0, 'cpu')
        replay.add_episode(make_episode(0, 3, True))
        batch = replay.sample(8)
        self.assertEqual(batch['obs_emb'].shape, (8, 1))
        self.assertEqual(batch['next_obs_emb'].shape, (8, 1))
        self.assertEqual(batch['actions'].shape, (8, 5, 1))
        self.assertEqual(batch['rewards'].dtype, torch.float32)
        self.assertEqual(batch['discounts'].dtype, torch.float32)
        self.assertEqual(batch['dones'].dtype, torch.bool)
        replay.add_episode(make_episode(100, 2, False))
        self.assertTrue((replay.sample(512)['obs_emb'] >= 100).any())

    def test_fifo_wraparound_preserves_episode_windows(self):
        replay = DenseEpisodeReplayBuffer(4, 5, 0.5, 'cpu', buffer_size=11)
        replay.add_episode(make_episode(0, 4, True))
        replay.add_episode(make_episode(100, 3, False))
        storage = replay.data
        replay.add_episode(make_episode(200, 4, True))
        self.assertIs(replay.data, storage)
        self.assertEqual(replay.size(), 7)
        self.assertEqual(list(replay.episode_lengths), [3, 4])
        batch = replay.sample(4096)
        firsts = batch['obs_emb'][:, -1]
        self.assertEqual(set(firsts.tolist()), {100., 101., 102., 200., 201., 202., 203.})
        for row, first in enumerate(firsts.tolist()):
            offset, length = (100, 3) if first < 200 else (200, 4)
            t = int(first) - offset
            last = length - 1
            np.testing.assert_array_equal(
                batch['obs_emb'][row], [offset + max(t - lag, 0) for lag in (3, 2, 1, 0)])
            np.testing.assert_array_equal(
                batch['next_obs_emb'][row], [offset + max(last + 1 - lag, 0) for lag in (3, 2, 1, 0)])
            np.testing.assert_array_equal(
                batch['actions'][row, :, 0], [-(offset + min(t + j, last)) for j in range(5)])
            self.assertEqual(batch['valid_steps'][row], length - t)
            self.assertEqual(batch['terminated'][row], offset == 200)
            self.assertEqual(batch['truncated'][row], offset == 100)
            self.assertAlmostEqual(batch['rewards'][row].item(),
                                   0.5 ** (last - t) if offset == 200 else 0.)

    def test_full_capacity_and_oversized_episode(self):
        with self.assertRaises(ValueError):
            DenseEpisodeReplayBuffer(1, 2, 1., 'cpu', buffer_size=1)
        replay = DenseEpisodeReplayBuffer(1, 2, 1., 'cpu', buffer_size=6)
        for offset in (0, 10, 20):
            replay.add_episode(make_episode(offset, 2, False))
        self.assertEqual(list(replay.episode_lengths), [2, 2])
        with self.assertRaises(ValueError):
            replay.add_episode(make_episode(100, 6, True))
        self.assertEqual(replay.size(), 4)
        replay.add_episode(make_episode(200, 5, True))
        self.assertEqual(replay.size(), 5)
        self.assertEqual(list(replay.episode_lengths), [5])
        self.assertEqual(set(replay.sample(1024)['obs_emb'][:, 0].tolist()),
                         {200., 201., 202., 203., 204.})
        replay.add_episode(make_episode(300, 1, False))
        self.assertEqual(replay.size(), 1)
        batch = replay.sample(8)
        self.assertTrue((batch['obs_emb'] == 300).all())
        self.assertTrue((batch['next_obs_emb'] == 301).all())
        self.assertTrue((batch['actions'] == -300).all())

    def test_sampling_is_uniform_over_transitions(self):
        torch.manual_seed(42)
        replay = DenseEpisodeReplayBuffer(1, 1, 1., 'cpu', buffer_size=12)
        replay.add_episode(make_episode(0, 1, True, task_id=0))
        replay.add_episode(make_episode(100, 9, False, task_id=7))
        first = replay.sample(20000)['obs_emb'][:, 0]
        self.assertAlmostEqual((first == 0).float().mean().item(), 0.1, delta=0.015)
        self.assertAlmostEqual((first == 108).float().mean().item(), 0.1, delta=0.015)

    def test_task_indices_follow_global_fifo(self):
        replay = DenseEpisodeReplayBuffer(1, 2, 1., 'cpu', buffer_size=12)
        expected = []
        position = 0
        for task_id, length in ((0, 4), (7, 3), (0, 2), (42, 5), (0, 1), (7, 6)):
            replay.add_episode(make_episode(position, length, True, task_id=task_id))
            expected.append((task_id, position, length))
            position += length + 1
            while sum(entry[2] + 1 for entry in expected) > replay.buffer_size:
                expected.pop(0)
            self.assertEqual(list(replay.episodes), expected)
            self.assertEqual(replay.size(), sum(entry[2] for entry in expected))
            self.assertEqual(set(replay.task_episodes), {entry[0] for entry in expected})
            self.assertEqual(set(replay.task_num_steps), set(replay.task_episodes))
            for identity, entries in replay.task_episodes.items():
                self.assertEqual(list(entries), [entry for entry in expected if entry[0] == identity])
                self.assertEqual(replay.task_num_steps[identity], sum(entry.length for entry in entries))
                for entry in entries:
                    self.assertTrue(any(entry is global_entry for global_entry in replay.episodes))
                    slots = torch.arange(entry.start, entry.start + entry.length) % replay.buffer_size
                    term = (entry.start + entry.length) % replay.buffer_size
                    self.assertTrue((replay.data['start'][slots] == entry.start).all())
                    self.assertTrue((replay.data['end'][slots] == entry.start + entry.length).all())
                    self.assertEqual(replay.data['start'][term].item(), -1)
                    self.assertEqual(replay.data['end'][term].item(), -1)
                    self.assertTrue(torch.isnan(replay.data['actions'][term]).all())
                    self.assertTrue(torch.isnan(replay.data['rewards'][term]))
                    self.assertTrue(torch.isnan(replay.data['rtg'][term]))
            live = {float(start + offset) for _, start, length in expected for offset in range(length)}
            self.assertEqual(set(replay.sample(1024)['obs_emb'][:, 0].tolist()), live)

    def test_terminal_slot_sentinels_and_unified_shapes(self):
        replay = DenseEpisodeReplayBuffer(2, 3, 0.9, 'cpu', buffer_size=8)
        replay.add_episode(make_episode(0, 3, True))
        self.assertNotIn('next_obs_emb', replay.data)
        for value in replay.data.values():
            self.assertEqual(value.shape[0], 8)
        bad = make_episode(10, 2, False)
        bad['steps']['obs_emb'] = bad['steps']['obs_emb'][:-1]
        with self.assertRaises(ValueError):
            replay.add_episode(bad)
        buggy_batch = replay._get_samples(torch.tensor([3]))
        self.assertTrue(torch.isnan(buggy_batch['actions']).all())
        self.assertTrue(torch.isnan(buggy_batch['rewards']).all())
        self.assertTrue(torch.isnan(buggy_batch['rtg']).all())

    def test_subclass_sampling_and_batch_hooks(self):
        class SelectedEpisodeReplay(DenseEpisodeReplayBuffer):
            def _sample_indices(self, batch_size):
                entry = self.task_episodes[7][-1]
                return entry.start + torch.arange(batch_size, device=self.device) % entry.length

            def _get_samples(self, indices):
                batch = super()._get_samples(indices)
                batch['sample_start'] = indices.clone()
                return batch

        replay = SelectedEpisodeReplay(1, 2, 1., 'cpu', buffer_size=9)
        replay.add_episode(make_episode(0, 4, True, task_id=0))
        replay.add_episode(make_episode(100, 4, False, task_id=7))
        batch = replay.sample(6)
        torch.testing.assert_close(batch['sample_start'], torch.tensor([5, 6, 7, 8, 5, 6]))
        torch.testing.assert_close(batch['obs_emb'][:, 0], torch.tensor([100., 101., 102., 103., 100., 101.]))
        torch.testing.assert_close(batch['valid_steps'], torch.tensor([2, 2, 2, 1, 2, 2]))
        self.assertEqual(replay.task_num_steps, {7: 4})

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_gpu_residency_and_window_parity_after_eviction(self):
        for n_obs_steps in (1, 4):
            cpu = DenseEpisodeReplayBuffer(n_obs_steps, 5, 0.5, 'cpu', buffer_size=11)
            gpu = DenseEpisodeReplayBuffer(n_obs_steps, 5, 0.5, 'cuda:0', buffer_size=11)
            for offset, length, success in ((0, 4, True), (100, 3, False), (200, 4, True)):
                episode = make_episode(offset, length, success, task_id=offset // 100)
                cpu.add_episode(episode)
                gpu.add_episode(episode)
            self.assertEqual(gpu.step_slots.device.type, 'cuda')
            for key in gpu.data:
                self.assertEqual(gpu.data[key].device.type, 'cuda')
            indices = torch.arange(cpu.size())
            with patch('torch.randint', side_effect=lambda *args, device: indices.to(device)):
                expected = cpu.sample(len(indices))
                actual = gpu.sample(len(indices))
            for key, value in actual.items():
                self.assertEqual(value.device.type, 'cuda')
                torch.testing.assert_close(value.cpu(), expected[key])


class TaskBucketDenseReplayTest(unittest.TestCase):
    def test_eviction_stays_in_task_and_success_and_failure_share_fifo(self):
        replay = TaskBucketDenseEpisodeReplayBuffer(2, 3, 0.5, 'cpu', [1, 7], buffer_size=15)
        self.assertEqual([bucket.buffer_size for bucket in replay.buckets.values()], [8, 7])
        replay.add_episode(make_episode(100, 6, True, task_id=7))
        replay.add_episode(make_episode(0, 3, True, task_id=1))
        replay.add_episode(make_episode(10, 3, False, task_id=1))
        replay.add_episode(make_episode(20, 2, False, task_id=1))
        self.assertEqual(replay.size(), 11)
        with self.assertRaises(ValueError):
            replay.add_episode(make_episode(200, 7, False, task_id=7))
        batch = replay.sample(2048)
        last_obs = batch['obs_emb'][:, -1]
        self.assertEqual(set(last_obs.tolist()), {10, 11, 12, 20, 21, *range(100, 106)})
        self.assertEqual((last_obs >= 100).sum().item(), 1024)
        torch.testing.assert_close(batch['actions'][:, 0, 0], -last_obs)
        torch.testing.assert_close(batch['next_obs_emb'][:, -1], last_obs + batch['valid_steps'])
        torch.testing.assert_close(batch['rtg'], (last_obs >= 100).float())

    def test_balanced_batches_skip_empty_tasks_and_handle_remainders(self):
        replay = TaskBucketDenseEpisodeReplayBuffer(1, 3, 1., 'cpu', [3, 7, 9], buffer_size=60)
        with self.assertRaises(ValueError):
            replay.sample(8)
        replay.add_episode(make_episode(300, 1, False, task_id=3))
        self.assertEqual(replay.sample(8)['obs_emb'].flatten().tolist(), [300.] * 8)
        replay.add_episode(make_episode(700, 15, True, task_id=7))
        replay.add_episode(make_episode(900, 2, True, task_id=9))
        for batch_size in (1, 2, 3, 5, 256):
            batch = replay.sample(batch_size)
            task_ids = batch['obs_emb'][:, 0].long() // 100
            counts = [(task_ids == task_id).sum().item() for task_id in (3, 7, 9)]
            self.assertEqual(sum(counts), batch_size)
            self.assertLessEqual(max(counts) - min(counts), 1)
            self.assertTrue(all(len(values) == batch_size for values in batch.values()))


if __name__ == '__main__':
    unittest.main()
