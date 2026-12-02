"""Evaluate a Kitchen checkpoint using its training runner and camera setting."""

import json
import pathlib
import random

import click


def summarize_task_completion(episodes, tasks):
    """Rows are instructed tasks; columns are independently completed tasks."""
    task_ids = sorted(task['task_id'] for task in tasks.values())
    instruction_task_ids = sorted({episode['task_id'] for episode in episodes})
    rates = []
    off_instruction_rates = []
    wrong_only_rates = []
    for task_id in instruction_task_ids:
        selected = [episode for episode in episodes if episode['task_id'] == task_id]
        completed = [set(episode['completed_task_ids']) for episode in selected]
        rates.append([sum(other in ids for ids in completed) / len(selected)
                      for other in task_ids])
        off_instruction_rates.append(
            sum(bool(ids - {task_id}) for ids in completed) / len(selected))
        wrong_only_rates.append(
            sum(bool(ids) and task_id not in ids for ids in completed) / len(selected))
    return dict(
        task_ids=task_ids,
        instruction_task_ids=instruction_task_ids,
        completion_rates=rates,
        off_instruction_rates=off_instruction_rates,
        wrong_only_rates=wrong_only_rates,
        criterion='Each task uses only its goal joints, with error < 15% of joint range '
                  'for at least success_required_steps cumulative control steps.')


@click.command()
@click.option('-c', '--checkpoint', type=click.Path(exists=True, dir_okay=False), required=True)
@click.option('-o', '--output-dir', type=click.Path(file_okay=False), required=True)
@click.option('-d', '--device', default='cuda:0', show_default=True)
@click.option('--n-rollouts', default=None, type=click.IntRange(min=1),
    help='Episodes per task; defaults to checkpoint runner.n_test.')
@click.option('--n-envs', default=None, type=click.IntRange(min=1),
    help='Parallel environments; defaults to checkpoint runner.n_envs.')
@click.option('--max-steps', default=None, type=click.IntRange(min=1))
@click.option('--success-required-steps', default=None, type=click.IntRange(min=1))
@click.option('-t', '--n-action-steps', default=None, type=click.IntRange(min=1))
@click.option('-n', '--num-inference-steps', default=None, type=click.IntRange(min=1))
@click.option('--seed', default=None, type=int,
    help='First environment seed for every task; defaults to the checkpoint setting.')
@click.option('--policy-seed', default=0, type=int, show_default=True,
    help='Seed for policy sampling; training evaluations use their current RNG state.')
@click.option('--render-device-id', default=None, type=click.IntRange(0, 3))
@click.option('--dataset-root', default=None, type=click.Path(exists=True, file_okay=False))
@click.option('--embedding-dir', default=None, type=click.Path(exists=True, file_okay=False))
@click.option('--record-video/--no-record-video', default=False, show_default=True)
@click.option('--n-vis', default=5, type=click.IntRange(min=0), show_default=True,
    help='Maximum number of rollout videos per task.')
def main(checkpoint, output_dir, device, n_rollouts, n_envs, max_steps,
        success_required_steps, n_action_steps, num_inference_steps, seed,
        policy_seed, render_device_id, dataset_root, embedding_dir, record_video, n_vis):
    import dill
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import torch
    from zprl.common.task_language import resolve_task_language_shape

    OmegaConf.register_new_resolver('eval', eval, replace=True)
    with open(checkpoint, 'rb') as file:
        payload = torch.load(file, map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']
    if cfg.task.name != 'kitchen_image':
        raise click.ClickException(f'Expected kitchen_image checkpoint, got {cfg.task.name}')
    if cfg.task.shape_meta.action.get('representation') != 'absolute_joint_position':
        raise click.ClickException(
            'This evaluator requires an absolute joint position checkpoint. '
            'Velocity checkpoints cannot be used with the current Kitchen environment.')
    runner_cfg = OmegaConf.create(OmegaConf.to_container(cfg.task.env_runner, resolve=True))
    if dataset_root is not None:
        runner_cfg.dataset_root = dataset_root
        if embedding_dir is None:
            embedding_dir = str(pathlib.Path(dataset_root) / 'language_embeddings')
    if embedding_dir is not None:
        cfg.task.language.embedding_dir = embedding_dir
        runner_cfg.embedding_dir = embedding_dir
    resolve_task_language_shape(cfg)
    policy = hydra.utils.instantiate(cfg.policy)
    state_key = 'ema_model' if cfg.training.use_ema else 'model'
    policy.load_state_dict(payload['state_dicts'][state_key])
    policy = policy.to(torch.device(device)).requires_grad_(False).eval()
    checkpoint_epoch = dill.loads(payload['pickles']['epoch'])
    del payload
    if num_inference_steps is not None:
        policy.num_inference_steps = num_inference_steps
    if n_action_steps is None:
        n_action_steps = policy.n_action_steps
    available = policy.horizon - policy.n_obs_steps + 1
    if n_action_steps > available:
        raise click.BadParameter(f'must be at most {available} for this checkpoint',
                                 param_hint='--n-action-steps')
    policy.n_action_steps = n_action_steps
    runner_cfg.n_action_steps = n_action_steps
    runner_cfg.n_obs_steps = policy.n_obs_steps
    for key, value in dict(n_test=n_rollouts, n_envs=n_envs, max_steps=max_steps,
            success_required_steps=success_required_steps, test_start_seed=seed,
            render_device_id=render_device_id).items():
        if value is not None:
            runner_cfg[key] = value
    if runner_cfg.n_test % runner_cfg.n_envs:
        raise click.BadParameter('must be divisible by --n-envs', param_hint='--n-rollouts')
    random.seed(policy_seed)
    np.random.seed(policy_seed)
    torch.manual_seed(policy_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output = pathlib.Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runner_cfg.track_task_completion = True
    runner = hydra.utils.instantiate(runner_cfg, output_dir=str(output),
                                    record_video=record_video, n_vis=n_vis)
    try:
        metrics = runner.run(policy)
        task_completion = summarize_task_completion(runner.last_results, runner.tasks)
        result = dict(metrics=metrics, episodes=runner.last_results,
            task_completion=task_completion,
            checkpoint=str(pathlib.Path(checkpoint).resolve()), checkpoint_epoch=checkpoint_epoch,
            state_key=state_key, device=str(device), policy_seed=policy_seed,
            n_action_steps=n_action_steps, num_inference_steps=policy.num_inference_steps,
            runner=OmegaConf.to_container(runner_cfg, resolve=True),
            record_video=record_video, n_vis=n_vis)
        with (output / 'eval_log.json').open('w') as file:
            json.dump(result, file, indent=2, allow_nan=False)
        click.echo(json.dumps(metrics, indent=2, allow_nan=False))
        click.echo('Task completion rates (rows = instruction, columns = completed task)')
        click.echo(json.dumps(task_completion, indent=2, allow_nan=False))
    finally:
        runner.close()


if __name__ == '__main__':
    main()
