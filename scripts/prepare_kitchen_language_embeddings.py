"""Cache Kitchen instructions with a frozen CLIP text encoder.

Run from the repository root in the zprl environment:
    python scripts/prepare_kitchen_language_embeddings.py

Dependencies: torch, transformers==4.46.3, huggingface_hub, numpy, omegaconf.
The NPZ contains embeddings [N,D], task_ids [N], task_names [N], and
instructions [N]. Read it with np.load(path, allow_pickle=False).
Row i belongs to task ID i; IDs and instructions are explicit in the YAML.
Only the preprocessing process imports the text model. MiniLM and
Qwen3-Embedding are planned backends, not implemented here yet.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]


def ordered_tasks(tasks):
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError('tasks must be a non-empty task_name -> task mapping')
    for name, task in tasks.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(task, dict):
            raise ValueError('Each task needs a non-empty name and a mapping')
        if type(task.get('task_id')) is not int:
            raise ValueError(f'{name}: task_id must be an integer')
        text = task.get('instruction')
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f'{name}: instruction must be a non-empty string')
    if sorted(task['task_id'] for task in tasks.values()) != list(range(len(tasks))):
        raise ValueError('task_id values must be unique and contiguous from 0')
    return dict(sorted(tasks.items(), key=lambda item: item[1]['task_id']))


def encode_clip(instructions, preset, device, cache_dir, local_files_only):
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, CLIPTextModelWithProjection

    # Resolve main/tag once, then load tokenizer and model from the same commit.
    config_path = hf_hub_download(
        preset['model_id'], 'config.json', revision=preset['revision'],
        cache_dir=cache_dir, local_files_only=local_files_only)
    revision = Path(config_path).parent.name
    load_kwargs = dict(
        revision=revision, cache_dir=cache_dir,
        local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(preset['model_id'], **load_kwargs)
    model, loading_info = CLIPTextModelWithProjection.from_pretrained(
        preset['model_id'], output_loading_info=True, **load_kwargs)
    if loading_info['missing_keys'] or loading_info['mismatched_keys']:
        raise ValueError(f'Incomplete CLIP text weights: {loading_info}')
    model = model.to(device).eval()
    model.requires_grad_(False)

    # Fail on long instructions instead of silently changing their meaning.
    tokens = tokenizer(instructions, padding=True, truncation=False,
                       return_tensors='pt')
    max_length = model.config.max_position_embeddings
    if tokens['input_ids'].shape[1] > max_length:
        raise ValueError(f'Instruction exceeds CLIP context length {max_length}')
    tokens = {key: value.to(device) for key, value in tokens.items()}
    with torch.inference_mode():
        features = model(**tokens).text_embeds.float()
        if not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
            raise ValueError('CLIP produced non-finite or zero features')
        embeddings = F.normalize(features, dim=-1).cpu().numpy()

    expected_shape = (len(instructions), preset['embedding_dim'])
    if embeddings.shape != expected_shape:
        raise ValueError(f'Expected {expected_shape}, got {embeddings.shape}')
    metadata = dict(
        model_id=preset['model_id'], requested_revision=preset['revision'],
        revision=revision, tokenizer_revision=revision,
        pooling='eos', projection='text_projection', normalization='l2',
        input_template='{instruction}', truncation=False,
        max_length=max_length, device=str(device))
    return embeddings, metadata


def save_cache(output_dir, model_name, tasks, embeddings, metadata, overwrite=False):
    npz_path = output_dir / f'{model_name}.npz'
    manifest_path = output_dir / f'{model_name}.json'
    if not overwrite and (npz_path.exists() or manifest_path.exists()):
        raise FileExistsError(f'Cache already exists in {output_dir}; use --overwrite')
    if embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError('Embeddings must be finite float32 values')
    if embeddings.ndim != 2 or embeddings.shape[0] != len(tasks):
        raise ValueError('Embedding rows must match tasks')
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-6):
        raise ValueError('Embeddings must have unit L2 norm')

    output_dir.mkdir(parents=True, exist_ok=True)
    # Write complete files before publishing. The checksum detects an interrupted
    # update between the two replacements; consumers must check the manifest.
    with tempfile.TemporaryDirectory(prefix='.language-', dir=output_dir) as temp:
        temp_npz = Path(temp) / npz_path.name
        temp_json = Path(temp) / manifest_path.name
        np.savez_compressed(
            temp_npz, embeddings=embeddings,
            task_ids=np.asarray([task['task_id'] for task in tasks.values()], dtype=np.int64),
            task_names=np.asarray(list(tasks)),
            instructions=np.asarray([task['instruction'] for task in tasks.values()]))
        manifest = dict(
            schema_version=1, model_name=model_name, **metadata,
            embedding_dim=embeddings.shape[1], dtype=str(embeddings.dtype),
            shape=list(embeddings.shape),
            tasks=[dict(task_name=name, **task) for name, task in tasks.items()],
            npz_sha256=hashlib.sha256(temp_npz.read_bytes()).hexdigest(),
            library_versions={name: importlib.metadata.version(name) for name in
                              ('torch', 'transformers', 'tokenizers',
                               'huggingface_hub', 'numpy', 'omegaconf')})
        temp_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        os.replace(temp_npz, npz_path)
        os.replace(temp_json, manifest_path)
    return npz_path, manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'zprl/config/task/kitchen_image.yaml')
    parser.add_argument('--model', choices=['clip'], default=None,
                        help='Override lang_model (default: clip)')
    parser.add_argument('--device', default='cpu', help='CPU suffices for five instructions')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--cache-dir', type=Path, default=None,
                        help='Hugging Face model download cache, separate from embeddings')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    # Preserve task.* interpolation without resolving training-only fields
    # (horizon, padding and the dataset-derived language shape).
    root_cfg = OmegaConf.create({'task': OmegaConf.load(args.config)})
    cfg = root_cfg.task
    model_name = args.model or cfg.lang_model
    if model_name != 'clip':
        parser.error('Only clip is implemented; MiniLM and Qwen3-Embedding are planned')
    preset = OmegaConf.to_container(cfg.language.presets[model_name], resolve=True)
    tasks = ordered_tasks(OmegaConf.to_container(cfg.tasks, resolve=True))
    output_dir = args.output_dir or Path(cfg['language']['embedding_dir'])
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if not args.overwrite and any((output_dir / f'{model_name}.{ext}').exists()
                                  for ext in ('npz', 'json')):
        raise FileExistsError(f'Cache already exists in {output_dir}; use --overwrite')

    print(f'Encoding {len(tasks)} instructions with {preset["model_id"]} on {args.device}',
          flush=True)
    embeddings, metadata = encode_clip(
        [task['instruction'] for task in tasks.values()],
        preset, args.device, args.cache_dir, args.local_files_only)
    paths = save_cache(output_dir, model_name, tasks, embeddings, metadata, args.overwrite)
    print(f'Saved {embeddings.shape} {embeddings.dtype} embeddings: {paths[0]}')
    print(f'Manifest: {paths[1]}')


if __name__ == '__main__':
    main()
