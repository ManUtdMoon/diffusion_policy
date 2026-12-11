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
import torch
import tqdm
import wandb

from zprl.buffer.dense_episode_replay_buffer import DenseEpisode, TaskBucketDenseEpisodeReplayBuffer
from zprl.common.json_logger import JsonLogger
from zprl.common.task_language import load_task_language, resolve_task_language_shape
from zprl.env.kitchen.kitchen_image_wrapper import (
    KitchenEarlyStopWrapper, KitchenImageWrapper, kitchen_action_space)
from zprl.gym_util.async_vector_env import AsyncVectorEnv
from zprl.gym_util.multistep_wrapper import MultiStepWrapper
from zprl.policy.bon_policy import BoNPolicy
from zprl.workspace.base_workspace import BaseWorkspace


@dataclass
class PendingEpisode:
    initial_obs: dict
    chunks: list = field(default_factory=list)

    @classmethod
    def from_reset(cls, obs, index):
        # Only the most recent frame of the stacked reset observation is real.
        return cls({key: value[index, -1:].copy() for key, value in obs.items()})

    def __len__(self):
        return sum(len(chunk['rewards']) for chunk in self.chunks)


@torch.no_grad()
def prepare_episode(pending, base_policy, encode_batch_size, gamma, task_id, episode_success) -> DenseEpisode:
    frames = {key: np.concatenate([first] + [c['next_obs'][key] for c in pending.chunks])
              for key, first in pending.initial_obs.items()}
    embeddings = []
    for start in range(0, len(pending) + 1, encode_batch_size):
        obs = {key: torch.from_numpy(value[start:start + encode_batch_size, None]).to(base_policy.device)
               for key, value in frames.items()}
        embeddings.append(base_policy.encode_obs(obs).cpu().numpy())
    emb = np.concatenate(embeddings)
    steps = {key: np.concatenate([chunk[key] for chunk in pending.chunks])
             for key in ('actions', 'rewards', 'terminated', 'truncated')}
    actions = torch.from_numpy(steps['actions']).to(base_policy.device)
    steps['actions'] = base_policy.normalizer['action'].normalize(actions).cpu().numpy()
    rtg = np.empty(len(actions), dtype=np.float32)
    value = 0.
    for t in reversed(range(len(actions))):
        value = steps['rewards'][t] + gamma * value
        rtg[t] = value
    steps.update(obs_emb=emb, rtg=rtg)
    return dict(steps=steps, task_id=task_id, episode_success=episode_success)


class TrainOnlineBoNKitchenWorkspace(BaseWorkspace):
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

        # Load the frozen BC and configure the online critic.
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
        base = hydra.utils.instantiate(base_cfg.policy)
        base.load_state_dict(payload['state_dicts']['ema_model'])
        del payload

        base.to(train.device)
        self.critic = hydra.utils.instantiate(
            cfg.critic, obs_dim=base.obs_feature_dim * base.n_obs_steps,
            action_dim=base.action_dim, n_action_steps=base.n_action_steps).to(train.device)
        self.policy = BoNPolicy(base, self.critic, cfg.policy.num_candidates)

        # Configure the training environments.
        env_cfg = task.env_runner
        n_obs_steps, n_action_steps = cfg.n_obs_steps, cfg.n_action_steps
        _, manifest = load_task_language(task.language.embedding_dir, task.lang_model, task.tasks)
        shape_meta = OmegaConf.to_container(task.shape_meta, resolve=True)
        shape_meta['obs']['lang_emb']['shape'] = [manifest['embedding_dim']]

        def env_fn(seed):
            env = KitchenImageWrapper(
                shape_meta=shape_meta, tasks=task.tasks, task_ids=task.task_ids,
                dataset_root=task.dataset_root, lang_model=task.lang_model,
                embedding_dir=task.language.embedding_dir, camera=task.camera,
                max_steps=env_cfg.max_steps, success_required_steps=env_cfg.success_required_steps,
                render_device_id=env_cfg.render_device_id, seed=seed)
            env = KitchenEarlyStopWrapper(env)
            return MultiStepWrapper(env, n_obs_steps, n_action_steps, return_dense=True)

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

        env_fns = [partial(env_fn, train.seed + i) for i in range(train.n_envs)]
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
            optimizers = self.critic.get_optimizer(train.q_lr)
            self.q_optimizer = optimizers['q_optimizer']
            self.v_optimizer = optimizers.get('v_optimizer')
            task_ids = task.task_ids
            if task_ids is None:
                task_ids = [spec.task_id for spec in task.tasks.values()]
            elif isinstance(task_ids, int):
                task_ids = [task_ids]
            replay = TaskBucketDenseEpisodeReplayBuffer(
                n_obs_steps, n_action_steps, cfg.single_gamma,
                device=self.policy.device, buffer_size=train.buffer_size, task_ids=task_ids
            )
            progress = stack.enter_context(
                tqdm.tqdm(
                    total=train.num_steps, desc='Sampling', unit='chunk', disable=train.debug,
                    mininterval=train.tqdm_interval_sec
                )
            )

            # Evaluate the frozen BC, then start one pending episode per training worker.
            baseline = self._evaluate(eval_runner, BoNPolicy(base, self.critic, num_candidates=1))
            record = {**baseline, 'info/chunk_step': 0, 'info/global_step': 0, 'info/global_update': 0}
            logger.log(record)
            wandb_run.log(record, step=0)
            obs = envs.reset()
            pending = [PendingEpisode.from_reset(obs, i) for i in range(train.n_envs)]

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
                    actions = self.policy.predict_action(tensors)['action'].cpu().numpy()
                    obs, _, dones, infos = envs.step(actions)
                    for i, info in enumerate(infos):
                        self.control_steps += info['executed_action_steps']
                        pending[i].chunks.append(info['dense'])
                        if dones[i]:
                            task_id = int(info['task_id'][-1])
                            success = bool(info['episode_success'][-1])
                            replay.add_episode(prepare_episode(
                                pending[i], base, train.batch_size, cfg.single_gamma, task_id, success))
                            outcomes[task_id].append(success)
                            self.num_episodes += 1
                            pending[i] = PendingEpisode.from_reset(obs, i)
                    self.global_step += train.n_envs
                    progress.update(train.n_envs)

                # Update Q from completed episodes. Carry fractional UTD across rounds.
                record = {}
                target_updates = int(self.global_step * Decimal(str(train.utd)))
                if self.num_episodes and target_updates > self.global_update:
                    self.critic.train()
                    for _ in tqdm.trange(target_updates - self.global_update, desc='Updating Q', leave=False,
                                         disable=train.debug, mininterval=train.tqdm_interval_sec):
                        batch = replay.sample(train.batch_size)
                        if self.v_optimizer is not None:
                            v_loss, v_info = self.critic.compute_value_loss(batch)
                            self.v_optimizer.zero_grad()
                            v_loss.backward()
                            torch.nn.utils.clip_grad_norm_(self.critic.v.parameters(), train.max_grad_norm)
                            self.v_optimizer.step()
                        loss, info = self.critic.compute_critic_loss(batch)
                        self.q_optimizer.zero_grad()
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_(self.critic.q.parameters(), train.max_grad_norm)
                        self.q_optimizer.step()
                        if self.v_optimizer is not None:
                            self.critic.update_target_q()
                        self.global_update += 1
                    if self.v_optimizer is not None:
                        record['loss/v_loss'] = v_loss.item()
                        info.update(v_info)
                    record.update({f'info/{key}': value.item() for key, value in info.items()})
                    record.update({'loss/critic_loss': loss.item(), 'loss/q_grad_norm': norm.item()})

                # Evaluate and save at the collection boundary.
                result = self._evaluate(eval_runner, self.policy, baseline['test/mean_score'])
                record.update(result)
                for name, task_spec in task.tasks.items():
                    results = outcomes[task_spec.task_id]
                    if results:
                        record[f'train/task-{task_spec.task_id}_sr'] = float(np.mean(results))
                lengths = [len(episode) for episode in pending]
                record.update({
                    'info/global_step': self.global_step * n_action_steps,
                    'info/chunk_step': self.global_step,
                    'info/global_update': self.global_update,
                    'info/num_episodes': self.num_episodes,
                    'info/pending_steps': sum(lengths),
                    'info/pending_lengths': lengths,
                    'info/pending_episodes': sum(length > 0 for length in lengths)
                })
                logger.log(record)
                wandb_run.log(record, step=self.global_step * n_action_steps)
                # self.save_checkpoint(tag=f'step_{self.global_step}', use_thread=False)

    def _evaluate(self, runner, policy, baseline_score=None):
        # Use repeatable policy noise without advancing the collection RNG.
        device = policy.device
        cuda_devices = [device] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.default_generator.manual_seed(runner.test_start_seed)
            if cuda_devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(runner.test_start_seed)
            metrics = runner.run(policy.eval())
        metrics['test/mean_delta'] = (
            0. if baseline_score is None else metrics['test/mean_score'] - baseline_score)
        path = Path(self.output_dir) / f'eval_step_{self.global_step}.json'
        path.write_text(json.dumps(dict(metrics=metrics, episodes=runner.last_results), indent=2))
        return metrics
