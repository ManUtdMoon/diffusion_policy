import copy
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from zprl.dataset.kitchen_image_dataset import KitchenImageDataset
from zprl.model.common.normalizer import LinearNormalizer


class KitchenDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        (cls.root / 'default').mkdir()
        language_dir = cls.root / 'language_embeddings'
        language_dir.mkdir()
        cls.tasks = {f'task_{i}': dict(task_id=i, instruction=f'Instruction {i}')
                     for i in range(5)}
        for task_id, name in enumerate(cls.tasks):
            episodes = []
            for index in range(60):
                length = 4 + index % 3
                value = task_id * 100 + index
                episodes.append(dict(
                    images=np.full((length, 8, 8, 3), index, dtype=np.uint8),
                    observations=np.full((length, 72), value, dtype=np.float32),
                    actions=np.broadcast_to(
                        value / 250 - 1.2 + np.arange(length, dtype=np.float32)[:, None] / 10,
                        (length, 9)).copy()))
            with (cls.root / 'default' / f'{name}_abs.pickle').open('wb') as file:
                pickle.dump(episodes, file)
        for model, dimension in [('clip', 5), ('alternative', 7)]:
            embeddings = np.eye(5, dimension, dtype=np.float32)
            npz_path = language_dir / f'{model}.npz'
            np.savez(npz_path, embeddings=embeddings,
                     task_ids=np.arange(5), task_names=np.array(list(cls.tasks)),
                     instructions=np.array([task['instruction'] for task in cls.tasks.values()]))
            manifest = dict(schema_version=1, model_name=model, embedding_dim=dimension,
                            dtype='float32', shape=[5, dimension], normalization='l2',
                            tasks=[dict(task_name=name, **task) for name, task in cls.tasks.items()],
                            npz_sha256=hashlib.sha256(npz_path.read_bytes()).hexdigest())
            (language_dir / f'{model}.json').write_text(json.dumps(manifest))
        cls.kwargs = dict(
            shape_meta={'obs': {'image': {'shape': [3, 8, 8], 'type': 'rgb'},
                                'robot_qpos': {'shape': [9], 'type': 'low_dim'},
                                'lang_emb': {'shape': [None], 'type': 'low_dim'}},
                        'action': {'shape': [9]}},
            dataset_root=str(cls.root), camera='default', tasks=cls.tasks,
            cache_dir=str(cls.root / 'cache'), horizon=4, n_obs_steps=2,
            pad_before=1, pad_after=3, num_train_demos_per_task=25,
            num_val_demos_per_task=2)
        cls.dataset = KitchenImageDataset(**cls.kwargs)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def make_dataset(self, **overrides):
        return KitchenImageDataset(**{**self.kwargs, **overrides})

    def test_shared_cache_and_nested_per_task_splits(self):
        small = self.dataset
        with mock.patch('zprl.dataset.kitchen_image_dataset.convert_kitchen_to_replay',
                        side_effect=AssertionError('Cache should be reused')):
            large = self.make_dataset(num_train_demos_per_task=50)
            changed = self.make_dataset(subset_seed=9)
            repeat = self.make_dataset()
        self.assertEqual(small.cache_path, large.cache_path)
        self.assertEqual(small.cache_path, changed.cache_path)
        self.assertEqual(small.replay_buffer.n_episodes, 300)
        np.testing.assert_array_equal(small.train_mask, repeat.train_mask)
        np.testing.assert_array_equal(small.val_mask, large.val_mask)
        np.testing.assert_array_equal(small.val_mask, changed.val_mask)
        self.assertFalse(np.array_equal(small.train_mask, changed.train_mask))
        self.assertTrue(np.all(~small.train_mask | large.train_mask))
        self.assertFalse(np.any(small.train_mask & small.val_mask))
        self.assertTrue(np.any(~(small.train_mask | small.val_mask)))
        for indices in small.task_episode_indices.values():
            self.assertEqual(small.train_mask[indices].sum(), 25)
            self.assertEqual(large.train_mask[indices].sum(), 50)
            self.assertEqual(small.val_mask[indices].sum(), 2)
        with self.assertRaisesRegex(ValueError, 'budget exceeds'):
            self.make_dataset(num_train_demos_per_task=59)

    def test_samples_padding_and_validation_isolation(self):
        for dataset, mask in [(self.dataset, self.dataset.train_mask),
                              (self.dataset.get_validation_dataset(), self.dataset.val_mask)]:
            for index, (start, end, sample_start, sample_end) in enumerate(dataset.sampler.indices):
                episode = np.searchsorted(dataset.episode_ends, start, side='right')
                self.assertTrue(mask[episode])
                self.assertLessEqual(end, dataset.episode_ends[episode])
                sample = dataset[index]
                task_id = dataset.episode_task_ids[episode]
                original = dataset.replay_buffer.meta['episode_source_index'][episode]
                self.assertEqual(sample['obs']['image'].shape, (2, 3, 8, 8))
                self.assertEqual(sample['action'].shape, (4, 9))
                time_indices = np.clip(np.arange(4) - sample_start, 0, end - start - 1)
                time_indices += start - dataset.episode_starts[episode]
                expected = (task_id * 100 + original) / 250 - 1.2 + time_indices.astype(np.float32) / 10
                np.testing.assert_allclose(sample['action'], np.broadcast_to(expected[:, None], (4, 9)))
                np.testing.assert_allclose(sample['obs']['image'], original / 255.)
                np.testing.assert_array_equal(sample['obs']['lang_emb'],
                    np.broadcast_to(np.eye(5)[task_id], (2, 5)))
                for tensor in [sample['action'], *sample['obs'].values()]:
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(tensor).all())

    def test_normalizer_uses_training_only_and_roundtrips(self):
        dataset = self.dataset
        # Inspect reads as well as statistics: unselected episodes must not enter fitting.
        fresh = self.make_dataset()
        with mock.patch.object(fresh, '_episode_data', wraps=fresh._episode_data) as read:
            normalizer = fresh.get_normalizer()
        self.assertEqual(read.call_count, 2)
        self.assertEqual([call.args[0] for call in read.call_args_list], ['robot_qpos', 'action'])
        for call in read.call_args_list:
            np.testing.assert_array_equal(call.args[1], fresh.train_mask)
        states = torch.from_numpy(dataset._episode_data('robot_qpos', dataset.train_mask))
        torch.testing.assert_close(normalizer['robot_qpos'].get_input_stats()['mean'], states.mean(0))
        actions = dataset.get_all_actions()
        stats = normalizer['action'].get_input_stats()
        torch.testing.assert_close(stats['min'], actions.amin(0))
        torch.testing.assert_close(stats['max'], actions.amax(0))
        torch.testing.assert_close(stats['mean'], actions.mean(0))
        normalized = normalizer['action'].normalize(actions)
        torch.testing.assert_close(normalized.amin(0), -torch.ones(9))
        torch.testing.assert_close(normalized.amax(0), torch.ones(9))
        torch.testing.assert_close(normalizer['action'].unnormalize(normalized), actions,
                                   atol=2e-7, rtol=1e-6)
        restored = LinearNormalizer()
        restored.load_state_dict(normalizer.state_dict())
        torch.testing.assert_close(restored['action'].normalize(actions), normalized, atol=0, rtol=0)
        validation = fresh.get_validation_dataset()
        self.assertIs(validation.get_normalizer(), normalizer)
        expected_count = np.diff(np.r_[0, dataset.episode_ends])[dataset.val_mask].sum()
        self.assertEqual(len(validation.get_all_actions()), expected_count)
        sample = dataset[0]['obs']
        torch.testing.assert_close(normalizer.normalize(sample)['lang_emb'], sample['lang_emb'])

    def test_absolute_actions_preserved_in_samples_and_cache(self):
        dataset = self.dataset
        raw = dataset.replay_buffer['action'][:]
        self.assertTrue(np.any(raw < -1))
        self.assertTrue(np.any(raw > 1))
        self.assertTrue(np.any((raw > -1) & (raw < 1)))
        cache_files = list((Path(dataset.cache_path) / 'data' / 'action').iterdir())
        checksums = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in cache_files}
        for view in [dataset, dataset.get_validation_dataset()]:
            expected = np.concatenate([
                raw[view.episode_starts[i]:view.episode_ends[i]]
                for i in np.flatnonzero(view.episode_mask)])
            np.testing.assert_array_equal(view.get_all_actions(), expected)
            for index in [0, len(view) - 1]:
                actions = view[index]['action']
                self.assertTrue(torch.isfinite(actions).all())
            self.assertTrue(torch.any(view.get_all_actions().abs() > 1))
        np.testing.assert_array_equal(dataset.replay_buffer['action'][:], raw)
        np.testing.assert_array_equal(self.make_dataset().replay_buffer['action'][:], raw)
        for path, checksum in checksums.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), checksum)
        metadata = dataset.replay_buffer.root.attrs['source_metadata']
        self.assertEqual(metadata['schema_version'], 2)
        self.assertEqual(metadata['action_representation'], 'absolute_joint_position')
        self.assertTrue(all(s['path'].endswith('_abs.pickle') for s in metadata['sources']))

    def test_language_switch_and_hydra_instantiation(self):
        cfg = OmegaConf.create(dict(_target_='zprl.dataset.kitchen_image_dataset.KitchenImageDataset',
                                    **self.kwargs))
        dataset = instantiate(cfg)
        self.assertEqual(dataset.shape_meta['obs']['lang_emb']['shape'], [5])
        self.assertEqual(list(cfg.shape_meta.obs.lang_emb.shape), [None])
        alternate = self.make_dataset(lang_model='alternative')
        self.assertEqual(alternate.cache_path, dataset.cache_path)
        self.assertEqual(alternate.shape_meta['obs']['lang_emb']['shape'], [7])
        self.assertEqual(alternate[0]['obs']['lang_emb'].shape, (2, 7))
        shape = copy.deepcopy(self.kwargs['shape_meta'])
        shape['obs']['lang_emb']['shape'] = [17]
        with self.assertRaisesRegex(ValueError, 'shape differs'):
            self.make_dataset(shape_meta=shape)
        tasks = copy.deepcopy(self.tasks)
        tasks['task_0']['instruction'] = 'Wrong instruction'
        with self.assertRaisesRegex(ValueError, 'instruction mismatch'):
            self.make_dataset(tasks=tasks)

    def test_worker_loading_and_empty_validation(self):
        loader = DataLoader(self.dataset, batch_size=3, num_workers=2, timeout=20)
        batch = next(iter(loader))
        self.assertEqual(batch['obs']['image'].shape, (3, 2, 3, 8, 8))
        self.assertTrue(torch.isfinite(batch['action']).all())
        dataset = self.make_dataset(num_val_demos_per_task=0)
        validation = dataset.get_validation_dataset()
        self.assertEqual(len(validation), 0)
        self.assertEqual(tuple(validation.get_all_actions().shape), (0, 9))

    def test_language_checksum_and_failed_cache_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            original = self.root / 'language_embeddings'
            (directory / 'clip.json').write_bytes((original / 'clip.json').read_bytes())
            (directory / 'clip.npz').write_bytes((original / 'clip.npz').read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                self.make_dataset(embedding_dir=directory)
        with tempfile.TemporaryDirectory() as temp:
            with mock.patch('zprl.dataset.kitchen_image_dataset.convert_kitchen_to_replay',
                            side_effect=RuntimeError('Interrupted conversion')):
                with self.assertRaisesRegex(RuntimeError, 'Interrupted conversion'):
                    self.make_dataset(cache_dir=temp)
            self.assertFalse(list(Path(temp).glob('*.zarr')))
            self.assertFalse(list(Path(temp).glob('.kitchen-*')))


if __name__ == '__main__':
    unittest.main()
