from typing import Dict
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np
import torch
import zarr
from filelock import FileLock
from numcodecs import Blosc
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from zprl.common.normalize_util import (
    array_to_stats, get_range_normalizer_from_stat, get_image_range_normalizer)
from zprl.common.pytorch_util import dict_apply
from zprl.common.replay_buffer import ReplayBuffer
from zprl.common.sampler import SequenceSampler
from zprl.common.task_language import load_task_language
from zprl.dataset.base_dataset import BaseImageDataset
from zprl.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


class KitchenImageDataset(BaseImageDataset):
    def __init__(self,
            shape_meta: dict,
            dataset_root: str,
            camera: str,
            tasks: dict,
            lang_model='clip',
            embedding_dir=None,
            num_train_demos_per_task=25,
            num_val_demos_per_task=2,
            split_seed=0,
            subset_seed=0,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=None,
            cache_dir='data_local/kitchen',
        ):
        if OmegaConf.is_config(tasks):
            tasks = OmegaConf.to_container(tasks, resolve=True)
        tasks = copy.deepcopy(tasks)
        ids = [task['task_id'] for task in tasks.values()]
        tasks = dict(sorted(tasks.items(), key=lambda item: item[1]['task_id']))

        dataset_root = Path(dataset_root).expanduser()
        if embedding_dir is None:
            embedding_dir = dataset_root / 'language_embeddings'
        language_embeddings, language_manifest = load_task_language(
            embedding_dir, lang_model, tasks)
        if OmegaConf.is_config(shape_meta):
            shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        shape_meta = copy.deepcopy(shape_meta)
        lang_shape = shape_meta['obs']['lang_emb']['shape']
        resolved_shape = [language_manifest['embedding_dim']]
        if lang_shape not in (None, '???', [None], resolved_shape):
            raise ValueError('Configured lang_emb shape differs from language cache')
        shape_meta['obs']['lang_emb']['shape'] = resolved_shape
        obs_meta = shape_meta['obs']
        image_shape = tuple(obs_meta['image']['shape'])

        # The full cache is independent of sampling seeds, budgets and language.
        sources = _source_metadata(dataset_root, camera, tasks, image_shape)
        cache_key = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:16]
        cache_dir = Path(cache_dir).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f'{camera}-{cache_key}.zarr'
        with FileLock(str(cache_path) + '.lock'):
            if not cache_path.exists():
                with tempfile.TemporaryDirectory(prefix='.kitchen-', dir=cache_dir) as temp:
                    staging_path = Path(temp) / 'replay.zarr'
                    convert_kitchen_to_replay(staging_path, sources)
                    if _source_metadata(dataset_root, camera, tasks, image_shape) != sources:
                        raise RuntimeError('Kitchen source files changed during conversion')
                    os.replace(staging_path, cache_path)
        replay_buffer = ReplayBuffer.create_from_path(str(cache_path), mode='r')
        if replay_buffer.root.attrs.get('source_metadata') != sources:
            raise ValueError('Kitchen cache metadata mismatch')

        episode_task_ids = replay_buffer.meta['episode_task_id'][:]
        episode_ends = replay_buffer.episode_ends[:]
        if (len(episode_task_ids) != len(episode_ends)
                or set(episode_task_ids.tolist()) != set(ids)):
            raise ValueError('Kitchen cache episode task IDs mismatch')
        train_mask = np.zeros(len(episode_ends), dtype=bool)
        val_mask = np.zeros_like(train_mask)
        task_episode_indices = dict()
        for name, task in tasks.items():
            task_id = task['task_id']
            indices = np.flatnonzero(episode_task_ids == task_id)
            task_episode_indices[task_id] = indices
            if num_train_demos_per_task + num_val_demos_per_task > len(indices):
                raise ValueError(f'{name}: train/val budget exceeds {len(indices)} episodes')
            split_rng = np.random.default_rng(np.random.SeedSequence([split_seed, task_id]))
            indices = split_rng.permutation(indices)
            val_mask[indices[:num_val_demos_per_task]] = True
            subset_rng = np.random.default_rng(np.random.SeedSequence([subset_seed, task_id]))
            train_indices = subset_rng.permutation(indices[num_val_demos_per_task:])
            train_mask[train_indices[:num_train_demos_per_task]] = True

        self.replay_buffer = replay_buffer
        self.cache_path = str(cache_path)
        self.shape_meta = shape_meta
        self.tasks = tasks
        self.language_embeddings = language_embeddings
        self.language_manifest = language_manifest
        self.episode_task_ids = episode_task_ids
        self.episode_ends = episode_ends
        self.episode_starts = np.concatenate([[0], episode_ends[:-1]])
        self.task_episode_indices = task_episode_indices
        self.train_mask = train_mask
        self.val_mask = val_mask
        self.episode_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps
        self.sampler = self._make_sampler(train_mask)
        self._normalizer = None
        self.split_manifest = dict(
            cache_key=cache_key, split_seed=split_seed, subset_seed=subset_seed,
            num_train_demos_per_task=num_train_demos_per_task,
            num_val_demos_per_task=num_val_demos_per_task,
            tasks={name: dict(
                task_id=task['task_id'],
                train=self._source_indices(train_mask, task['task_id']),
                val=self._source_indices(val_mask, task['task_id']))
                for name, task in tasks.items()})

    def _source_indices(self, mask, task_id):
        source_indices = self.replay_buffer.meta['episode_source_index'][:]
        return source_indices[mask & (self.episode_task_ids == task_id)].tolist()

    def _make_sampler(self, mask):
        key_first_k = dict()
        if self.n_obs_steps is not None:
            key_first_k = dict(image=self.n_obs_steps, robot_qpos=self.n_obs_steps)
        return SequenceSampler(
            replay_buffer=self.replay_buffer, sequence_length=self.horizon,
            pad_before=self.pad_before, pad_after=self.pad_after,
            keys=['image', 'robot_qpos', 'action'],
            key_first_k=key_first_k, episode_mask=mask)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.episode_mask = self.val_mask
        val_set.sampler = self._make_sampler(self.val_mask)
        # Both views use training-only statistics, even if validation is used first.
        val_set._normalizer = self.get_normalizer()
        return val_set

    def _episode_data(self, key, mask):
        array = self.replay_buffer[key]
        parts = [array[self.episode_starts[i]:self.episode_ends[i]]
                 for i in np.flatnonzero(mask)]
        if not parts:
            return np.empty((0,) + array.shape[1:], dtype=array.dtype)
        return np.concatenate(parts, axis=0)

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        if self._normalizer is None:
            normalizer = LinearNormalizer()
            stat = array_to_stats(self._episode_data('robot_qpos', self.train_mask))
            normalizer['robot_qpos'] = get_range_normalizer_from_stat(stat)
            # Targets are clipped to the original environment's [-1, 1] action
            # space when read, so no additional action rescaling is needed.
            normalizer['action'] = SingleFieldLinearNormalizer.create_identity()
            normalizer['image'] = get_image_range_normalizer()
            normalizer['lang_emb'] = SingleFieldLinearNormalizer.create_identity()
            self._normalizer = normalizer
        return self._normalizer

    def get_all_actions(self) -> torch.Tensor:
        actions = self._episode_data('action', self.episode_mask)
        return torch.from_numpy(np.clip(actions, -1., 1.))

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)
        T_slice = slice(self.n_obs_steps)
        obs_dict = dict()
        obs_dict['image'] = np.moveaxis(data['image'][T_slice], -1, 1).astype(np.float32) / 255.
        obs_dict['robot_qpos'] = data['robot_qpos'][T_slice].astype(np.float32)
        buffer_start = self.sampler.indices[idx, 0]
        episode_idx = np.searchsorted(self.episode_ends, buffer_start, side='right')
        embedding = self.language_embeddings[self.episode_task_ids[episode_idx]]
        obs_dict['lang_emb'] = np.broadcast_to(
            embedding, (len(obs_dict['image']), len(embedding))).copy()
        # RoboHive v0.0.5 MujocoEnv.step clips normalized velocity commands to
        # [-1, 1]. The demonstrations store pre-clip policy outputs; learn the
        # executed commands while preserving those raw values in the Zarr cache.
        # https://github.com/vikashplus/robohive/blob/v0.0.5/mj_envs/envs/env_base.py#L116
        actions = np.clip(data['action'], -1., 1.).astype(np.float32)
        return {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(actions)
        }


def _source_metadata(dataset_root, camera, tasks, image_shape):
    sources = []
    for name, task in tasks.items():
        path = (dataset_root / camera / f'{name}.pickle').resolve()
        stat = path.stat()
        sources.append(dict(task_name=name, task_id=task['task_id'],
                            path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return dict(schema_version=1, camera=camera, image_shape=list(image_shape), sources=sources)


def convert_kitchen_to_replay(cache_path, source_metadata):
    root = zarr.open_group(str(cache_path), mode='w')
    data_group = root.create_group('data')
    meta_group = root.create_group('meta')
    _, height, width = source_metadata['image_shape']
    compressor = Blosc(cname='zstd', clevel=3, shuffle=Blosc.BITSHUFFLE)
    data_group.create_dataset('image', shape=(0, height, width, 3),
                              chunks=(1, height, width, 3), dtype='u1', compressor=compressor)
    for key in ['robot_qpos', 'action']:
        data_group.create_dataset(key, shape=(0, 9), chunks=(256, 9),
                                  dtype='f4', compressor=compressor)
    episode_ends, task_ids, source_indices = [], [], []
    n_steps = 0
    for source in tqdm(source_metadata['sources'], desc='Caching Kitchen tasks'):
        with open(source['path'], 'rb') as file:
            episodes = pickle.load(file)
        if not isinstance(episodes, (list, tuple)) or not episodes:
            raise ValueError(f"Expected a nonempty episode list: {source['path']}")
        for index, episode in enumerate(episodes):
            images = np.asarray(episode['images'])
            actions = np.asarray(episode['actions'], dtype=np.float32)
            observations = np.asarray(episode['observations'], dtype=np.float32)
            length = len(actions)
            if (length == 0 or actions.shape != (length, 9)
                    or observations.ndim != 2 or observations.shape[0] != length
                    or observations.shape[1] < 9
                    or images.shape != (length, height, width, 3)
                    or images.dtype != np.uint8
                    or not np.isfinite(actions).all()
                    or not np.isfinite(observations[:, :9]).all()):
                raise ValueError(f"Invalid Kitchen episode {source['task_name']}:{index}")
            data_group['image'].append(images)
            data_group['robot_qpos'].append(observations[:, :9])
            data_group['action'].append(actions)
            n_steps += length
            episode_ends.append(n_steps)
            task_ids.append(source['task_id'])
            source_indices.append(index)
        del episodes, episode, images, actions, observations
    for key, values in [('episode_ends', episode_ends),
                        ('episode_task_id', task_ids),
                        ('episode_source_index', source_indices)]:
        meta_group.array(key, np.asarray(values, dtype=np.int64), compressor=None)
    root.attrs['source_metadata'] = source_metadata
    return ReplayBuffer(root)
