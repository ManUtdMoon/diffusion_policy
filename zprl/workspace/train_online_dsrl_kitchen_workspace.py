from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from decimal import Decimal
from functools import partial
import json
from pathlib import Path
import random

import dill
import gym
import hydra
import numpy as np
from omegaconf import OmegaConf
from stable_baselines3.common.type_aliases import ReplayBufferSamples
import torch
import tqdm
import wandb

from zprl.buffer.dense_episode_replay_buffer import TaskBucketDenseEpisodeReplayBuffer
from zprl.common.json_logger import JsonLogger
from zprl.common.task_language import load_task_language, resolve_task_language_shape
from zprl.env.kitchen.kitchen_image_wrapper import (
    KitchenEarlyStopWrapper, KitchenImageWrapper, kitchen_action_space, select_kitchen_tasks)
from zprl.gym_util.async_vector_env import AsyncVectorEnv
from zprl.gym_util.multistep_wrapper import MultiStepWrapper
from zprl.policy.noise_policy import SumPolicy
from zprl.workspace.base_workspace import BaseWorkspace


@dataclass
class PendingEpisode:
    chunks: list = field(default_factory=list)

    def append(self, obs_emb, nnoise, reward, executed_steps):
        self.chunks.append((obs_emb, nnoise, reward, executed_steps))

    def __len__(self):
        return sum(chunk[3] for chunk in self.chunks)


@torch.no_grad()
def encode_timeouts(base, infos):
    """Encode only pre-reset observations from workers that hit the time limit."""
    indices = [i for i, info in enumerate(infos) if info.get('TimeLimit.truncated', False)]
    if not indices:
        return {}
    frames = [infos[i]['terminal_observation'] for i in indices]
    obs = {key: torch.from_numpy(np.stack([frame[key] for frame in frames])).to(base.device)
           for key in frames[0]}
    return dict(zip(indices, base.encode_obs(obs).cpu().numpy()))


def prepare_episode(pending, single_gamma, task_id, episode_success, truncated, terminal_emb=None):
    """One replay step per BC decode, including a partially executed last chunk."""
    observations, noises, rewards, executed_steps = zip(*pending.chunks)
    length = len(noises)
    if terminal_emb is None:
        terminal_emb = np.zeros_like(observations[-1])
    obs_emb = np.stack([*observations, terminal_emb])
    discounts = np.power(single_gamma, executed_steps, dtype=np.float32)
    ends = np.arange(length) == length - 1
    rtg = np.empty(length, dtype=np.float32)
    value = 0.
    for t in reversed(range(length)):
        value = rewards[t] + discounts[t] * value
        rtg[t] = value
    steps = dict(obs_emb=obs_emb, actions=np.stack(noises), rewards=np.asarray(rewards, dtype=np.float32),
                 terminated=ends & (not truncated), truncated=ends & truncated, rtg=rtg, discounts=discounts)
    return dict(steps=steps, task_id=task_id, episode_success=episode_success)


def noise_batch(batch, bootstrap_at_done='truncated'):
    """The replay action is the normalized noise before scaling and horizon repetition."""
    done = batch['terminated']
    if bootstrap_at_done == 'never':
        done = done | batch['truncated']
    return ReplayBufferSamples(
        observations=batch['obs_emb'], actions=batch['actions'].squeeze(1),
        next_observations=batch['next_obs_emb'], dones=done.float().unsqueeze(1),
        rewards=batch['rewards'].unsqueeze(1), discounts=batch['discounts'].unsqueeze(1))


class TrainOnlineDSRLKitchenWorkspace(BaseWorkspace):
    include_keys = ('global_step', 'global_update', 'num_episodes', 'control_steps')

    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir)
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.global_step = self.global_update = self.num_episodes = self.control_steps = 0

    def run(self):
        cfg = self.cfg
        train = cfg.training
        task = cfg.online_task
        if min(train.n_envs, train.num_steps, train.training_freq, train.batch_size) < 1 or train.utd < 0:
            raise ValueError('Expected positive collection and batch sizes and nonnegative UTD')
        if train.training_freq % train.n_envs or train.num_steps % train.n_envs:
            raise ValueError('training_freq and num_steps must be multiples of n_envs for full-batch collection')
        if train.bootstrap_at_done not in ('truncated', 'never'):
            raise ValueError("bootstrap_at_done must be 'truncated' or 'never'")
        tasks = select_kitchen_tasks(task.tasks, task.task_ids)
        task_ids = [spec.task_id for spec in tasks.values()]
        if len(task_ids) * train.n_envs_per_task != train.n_envs:
            raise ValueError('Expected one fixed group of training environments per active task')

        # Load the frozen BC and configure the noise actor and critics.
        with open(task.base_ckpt, 'rb') as file:
            payload = torch.load(file, map_location='cpu', pickle_module=dill)
        base_cfg = payload['cfg']
        if (
            base_cfg.task.lang_model != task.lang_model
            or base_cfg.task.shape_meta.action.get('representation') != 'absolute_joint_position'
        ):
            raise ValueError('language model and action representation must match the Kitchen environment')
        base_cfg.task.language.embedding_dir = task.language.embedding_dir
        resolve_task_language_shape(base_cfg)
        base_cfg.policy.n_action_steps = cfg.n_action_steps
        base = hydra.utils.instantiate(base_cfg.policy)
        base.load_state_dict(payload['state_dicts']['ema_model'])
        del payload

        base.to(train.device).requires_grad_(False).eval()
        self.noise_policy = hydra.utils.instantiate(
            cfg.noise_policy, obs_dim=base.obs_feature_dim * base.n_obs_steps,
            action_dim=base.action_dim * cfg.n_noise_steps).to(train.device)
        self.policy = SumPolicy(
            noise_scale=train.noise_scale, n_noise_steps=cfg.n_noise_steps,
            base_policy=base, noise_policy=self.noise_policy)

        # Configure the training environments.
        env_cfg = task.env_runner
        n_obs_steps, n_action_steps = cfg.n_obs_steps, cfg.n_action_steps
        _, manifest = load_task_language(task.language.embedding_dir, task.lang_model, task.tasks)
        shape_meta = OmegaConf.to_container(task.shape_meta, resolve=True)
        shape_meta['obs']['lang_emb']['shape'] = [manifest['embedding_dim']]

        def env_fn(seed, task_id):
            env = KitchenImageWrapper(
                shape_meta=shape_meta, tasks=task.tasks, task_ids=task_id,
                dataset_root=task.dataset_root, lang_model=task.lang_model,
                embedding_dir=task.language.embedding_dir, camera=task.camera,
                max_steps=env_cfg.max_steps, success_required_steps=env_cfg.success_required_steps,
                render_device_id=env_cfg.render_device_id, seed=seed)
            env = KitchenEarlyStopWrapper(env)
            return MultiStepWrapper(env, n_obs_steps, n_action_steps,
                                    reward_agg_method='discounted_sum', gamma=cfg.single_gamma)

        def dummy_env_fn():
            # Declare spaces without creating a MuJoCo/EGL context in the parent.
            env = gym.Env()
            env.action_space = kitchen_action_space()
            env.observation_space = gym.spaces.Dict({
                key: gym.spaces.Box(0 if key == 'image' else -np.inf,
                                    1 if key == 'image' else np.inf,
                                    shape=tuple(meta['shape']), dtype=np.float32)
                for key, meta in shape_meta['obs'].items()})
            return MultiStepWrapper(env, n_obs_steps, n_action_steps)

        env_fns = [partial(env_fn, train.seed + i, task_ids[i // train.n_envs_per_task])
                   for i in range(train.n_envs)]
        with ExitStack() as stack:
            envs = AsyncVectorEnv(env_fns, dummy_env_fn=dummy_env_fn, context='spawn')
            stack.callback(envs.close)
            eval_runner = hydra.utils.instantiate(cfg.online_task.env_runner, output_dir=self.output_dir)
            stack.callback(eval_runner.close)

            wandb_run = wandb.init(
                dir=str(self.output_dir),
                config=OmegaConf.to_container(cfg, resolve=True),
                **cfg.logging
            )
            stack.callback(wandb_run.finish)
            logger = stack.enter_context(
                JsonLogger(
                    Path(self.output_dir) / 'logs.json.txt',
                    filter_fn=lambda key, value: True
                )
            )
            optimizers = self.noise_policy.get_optimizer(train.policy_lr, train.q_lr)
            self.q_optimizer = optimizers['q_optimizer']
            self.actor_optimizer = optimizers['actor_optimizer']
            self.alpha_optimizer = optimizers['alpha_optimizer']
            # Each decision already contains the full observation history and
            # a single noise vector. A sliding control-step window would mix decisions.
            replay = TaskBucketDenseEpisodeReplayBuffer(
                n_obs_steps=1, n_action_steps=1, gamma=self.noise_policy.gamma,
                device=self.policy.device, buffer_size=train.buffer_size, task_ids=task_ids
            )
            progress = stack.enter_context(
                tqdm.tqdm(
                    total=train.num_steps, desc='Sampling', unit='chunk', disable=train.debug,
                    mininterval=train.tqdm_interval_sec
                )
            )

            # Evaluate the frozen BC, then start one pending episode per training worker.
            baseline = self._evaluate(eval_runner, base)
            record = {**baseline, 'info/chunk_step': 0, 'info/global_step': 0, 'info/global_update': 0}
            logger.log(record)
            wandb_run.log(record, step=0)
            obs = envs.reset()
            pending = [PendingEpisode() for _ in range(train.n_envs)]
            task_counts = {task_id: defaultdict(int) for task_id in task_ids}

            while self.global_step < train.num_steps:
                # Collect exactly this round's chunk budget.
                round_end = min(self.global_step + train.training_freq, train.num_steps)
                outcomes = defaultdict(list)
                self.policy.eval()
                while self.global_step < round_end:
                    tensors = {
                        key: torch.from_numpy(value).to(self.policy.device)
                        for key, value in obs.items()
                    }
                    with torch.no_grad():
                        obs_emb = base.encode_obs(tensors)
                        result = self.policy.predict_train_action(
                            obs_emb, perturb=self.global_step >= train.learning_start)
                    obs, rewards, dones, infos = envs.step(result['action'].cpu().numpy())
                    timeouts = encode_timeouts(base, infos) if train.bootstrap_at_done == 'truncated' else {}
                    embeddings = obs_emb.cpu().numpy()
                    noises = result['nnoise'].cpu().numpy()
                    for i, info in enumerate(infos):
                        task_id = int(info['task_id'][-1])
                        task_counts[task_id]['chunk_step'] += 1
                        task_counts[task_id]['control_steps'] += info['executed_action_steps']
                        self.control_steps += info['executed_action_steps']
                        pending[i].append(embeddings[i], noises[i], rewards[i], info['executed_action_steps'])
                        if dones[i]:
                            success = bool(info['episode_success'][-1])
                            replay.add_episode(prepare_episode(
                                pending[i], cfg.single_gamma, task_id, success,
                                bool(info.get('TimeLimit.truncated', False)), timeouts.get(i)))
                            outcomes[task_id].append(success)
                            self.num_episodes += 1
                            pending[i] = PendingEpisode()
                    self.global_step += train.n_envs
                    progress.update(train.n_envs)

                # Update from completed episodes. Carry fractional UTD across rounds.
                record = {}
                target_updates = int(self.global_step * Decimal(str(train.utd)))
                if self.num_episodes and self.global_step >= train.learning_start and target_updates > self.global_update:
                    record.update(self._update(replay, target_updates))

                # Evaluate at the collection boundary.
                result = self._evaluate(eval_runner, self.policy, baseline['test/mean_score'])
                record.update(result)
                for task_id, counts in task_counts.items():
                    results = outcomes[task_id]
                    counts['num_episodes'] += len(results)
                    counts['num_successes'] += sum(results)
                    record.update({f'info/task-{task_id}_{key}': value for key, value in counts.items()})
                    if results:
                        record[f'train/task-{task_id}_sr'] = float(np.mean(results))
                lengths = [len(episode) for episode in pending]
                record.update({
                    'info/global_step': self.global_step * n_action_steps,
                    'info/chunk_step': self.global_step,
                    'info/control_steps': self.control_steps,
                    'info/global_update': self.global_update,
                    'info/num_episodes': self.num_episodes,
                    'info/pending_steps': sum(lengths),
                    'info/pending_lengths': lengths,
                    'info/pending_episodes': sum(length > 0 for length in lengths)
                })
                logger.log(record)
                wandb_run.log(record, step=self.global_step * n_action_steps)
            if train.save_checkpoint:
                self.save_checkpoint(tag=f'step_{self.global_step}', use_thread=False)

    def _update(self, replay, target_updates):
        train = self.cfg.training
        policy = self.noise_policy
        policy.train()
        metrics = {}
        for _ in tqdm.trange(target_updates - self.global_update, desc='Updating DSRL', leave=False,
                             disable=train.debug, mininterval=train.tqdm_interval_sec):
            batch = noise_batch(replay.sample(train.batch_size), train.bootstrap_at_done)
            loss, info = policy.compute_critic_loss(batch)
            self.q_optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.qs.parameters(), train.max_grad_norm)
            self.q_optimizer.step()
            self.global_update += 1
            if self.global_update % train.target_freq == 0:
                policy.target_update()
            if self.global_update % train.policy_freq == 0:
                policy.qs.requires_grad_(False)
                actor_loss, actor_info = policy.compute_actor_loss(batch)
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_norm = torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), train.max_grad_norm)
                self.actor_optimizer.step()
                policy.qs.requires_grad_(True)
                metrics.update({f'info/{key}': value for key, value in actor_info.items()})
                metrics.update({'loss/actor_loss': actor_loss.detach(), 'loss/actor_grad_norm': actor_norm})
                if policy.auto_alpha:
                    alpha_loss = policy.compute_alpha_loss(batch)
                    self.alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    self.alpha_optimizer.step()
                    metrics['loss/alpha_loss'] = alpha_loss.detach()
        metrics.update({f'info/{key}': value for key, value in info.items()})
        metrics.update({'loss/critic_loss': loss.detach() / policy.num_qs, 'loss/q_grad_norm': norm,
                        'loss/alpha': policy.log_alpha.detach().exp()})
        return {key: value.item() if torch.is_tensor(value) else value for key, value in metrics.items()}

    def _evaluate(self, runner, policy, baseline_score=None):
        # Use repeatable policy noise without advancing the collection RNG.
        device = policy.device
        cuda_devices = [device] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.default_generator.manual_seed(runner.test_start_seed)
            if cuda_devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(runner.test_start_seed)
            policy.eval()
            metrics = runner.run(policy)
        metrics['test/mean_delta'] = (
            0. if baseline_score is None else metrics['test/mean_score'] - baseline_score)
        path = Path(self.output_dir) / f'eval_step_{self.global_step}.json'
        path.write_text(json.dumps(dict(metrics=metrics, episodes=runner.last_results), indent=2))
        return metrics
