"""Read offline instruction embeddings without importing a text encoder."""

import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf


def resolve_task_language_shape(cfg):
    """Resolve cached language dimensions before constructing the policy."""
    if OmegaConf.select(cfg, 'task.lang_model') is None:
        return
    _, manifest = load_task_language(
        cfg.task.language.embedding_dir, cfg.task.lang_model, cfg.task.tasks)
    # train.py resolves interpolations before workspace creation, so these may
    # already be independent copies of the task's shape_meta.
    for path in ('task.shape_meta', 'shape_meta', 'policy.shape_meta',
                 'policy.obs_encoder.shape_meta', 'task.dataset.shape_meta',
                 'task.env_runner.shape_meta'):
        shape_meta = OmegaConf.select(cfg, path)
        if shape_meta is not None:
            shape_meta.obs.lang_emb.shape = [manifest['embedding_dim']]


def load_task_language(embedding_dir, lang_model, tasks):
    if not lang_model or Path(lang_model).name != lang_model:
        raise ValueError('lang_model must be a cache name')
    directory = Path(embedding_dir).expanduser()
    npz_path = directory / f'{lang_model}.npz'
    manifest = json.loads((directory / f'{lang_model}.json').read_text())
    if manifest['schema_version'] != 1 or manifest['model_name'] != lang_model:
        raise ValueError('Language cache schema or model name mismatch')
    if hashlib.sha256(npz_path.read_bytes()).hexdigest() != manifest['npz_sha256']:
        raise ValueError('Language cache checksum mismatch')

    with np.load(npz_path, allow_pickle=False) as cache:
        embeddings = cache['embeddings'].copy()
        task_ids = cache['task_ids'].tolist()
        task_names = cache['task_names'].tolist()
        instructions = cache['instructions'].tolist()
    if (embeddings.ndim != 2 or embeddings.shape[1] == 0
            or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all()
            or manifest['shape'] != list(embeddings.shape)
            or manifest['embedding_dim'] != embeddings.shape[1]
            or manifest['dtype'] != str(embeddings.dtype)):
        raise ValueError('Invalid language embedding shape, dtype or values')
    if not (len(task_ids) == len(task_names) == len(instructions) == len(embeddings)):
        raise ValueError('Language cache rows and labels differ in length')
    if len(set(task_ids)) != len(task_ids) or len(set(task_names)) != len(task_names):
        raise ValueError('Duplicate language task IDs or names')
    if set(task_names) != set(tasks):
        raise ValueError('Language cache task names do not match configured tasks')
    rows = [dict(task_name=name, task_id=task_id, instruction=instruction)
            for name, task_id, instruction in zip(task_names, task_ids, instructions)]
    if rows != manifest['tasks']:
        raise ValueError('Language cache labels do not match manifest')
    if manifest['normalization'] == 'l2' and not np.allclose(
            np.linalg.norm(embeddings, axis=1), 1, atol=1e-6):
        raise ValueError('Language embeddings are not L2 normalized')
    result = dict()
    for row, name in enumerate(task_names):
        task = tasks[name]
        if task_ids[row] != task['task_id'] or instructions[row] != task['instruction']:
            raise ValueError(f'Language task ID or instruction mismatch: {name}')
        result[task_ids[row]] = embeddings[row]
    return result, manifest
