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

from zprl.buffer.dense_episode_replay_buffer import ResRLDenseEpisodeReplayBuffer
from zprl.common.json_logger import JsonLogger
from zprl.common.task_language import load_task_language, resolve_task_language_shape
from zprl.env.kitchen.kitchen_image_wrapper import (
    KitchenEarlyStopWrapper, KitchenImageWrapper, kitchen_action_space, select_kitchen_tasks)
from zprl.gym_util.async_vector_env import AsyncVectorEnv
from zprl.gym_util.multistep_wrapper import MultiStepWrapper
from zprl.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from zprl.policy.residue_policy import SumPolicy
from zprl.workspace.base_workspace import BaseWorkspace


@dataclass
class PendingEpisode:
    chunks: list = field(default_factory=list)

    def append(self, dense, obs_emb, base_actions, res_actions):
        length = len(dense['rewards'])
        self.chunks.append(dict(
            dense, obs_emb=obs_emb, base_actions=base_actions[:length], res_actions=res_actions[:length]))

    def __len__(self):
        return sum(len(chunk['rewards']) for chunk in self.chunks)


@torch.no_grad()
def prepare_episode(pending, base_policy, encode_batch_size, gamma, task_id, episode_success):
    # Reuse the decision frames. Dense next_obs starts at frame 1 and ends
    # with the real terminal frame, even when the vector env has already reset.
    chunks = pending.chunks
    frames = {key: np.concatenate([c['next_obs'][key] for c in chunks])
              for key in chunks[0]['next_obs']}
    length = len(pending)
    emb = np.empty((length + 1, base_policy.obs_feature_dim), dtype=np.float32)
    starts = np.cumsum([0] + [len(c['rewards']) for c in chunks[:-1]])
    emb[starts] = np.stack([c['obs_emb'] for c in chunks])
    missing = np.ones(length + 1, dtype=bool)
    missing[starts] = False
    indices = np.flatnonzero(missing)
    for start in range(0, len(indices), encode_batch_size):
        rows = indices[start:start + encode_batch_size]
        obs = {key: torch.from_numpy(value[rows - 1, None]).to(base_policy.device)
               for key, value in frames.items()}
        emb[rows] = base_policy.encode_obs(obs).cpu().numpy()
    steps = {key: np.concatenate([chunk[key] for chunk in chunks])
             for key in ('base_actions', 'res_actions', 'rewards', 'terminated', 'truncated')}
    rtg = np.empty(length, dtype=np.float32)
    value = 0.
    for t in reversed(range(length)):
        value = steps['rewards'][t] + gamma * value
        rtg[t] = value
    steps.update(obs_emb=emb, rtg=rtg)
    return dict(steps=steps, task_id=task_id, episode_success=episode_success)


def validate_representation_layout(base, representation):
    """The direct language input must be an intact slice of each frozen BC frame."""
    encoder = base.obs_encoder
    if (not isinstance(encoder, MultiImageObsEncoder) or encoder.proprio_proj is not None
            or encoder.low_dim_keys != ['lang_emb', 'robot_qpos']
            or encoder.key_shape_map['lang_emb'] != (representation.lang_dim,)
            or encoder.key_shape_map['robot_qpos'] != (representation.qpos_dim,)
            or base.n_obs_steps != representation.n_obs_steps
            or base.obs_feature_dim <= representation.lang_dim + representation.qpos_dim):
        raise ValueError('Expected BC frames with [vision, lang_emb, robot_qpos] matching the Kitchen configuration')


@torch.no_grad()
def prediction_metrics(metadata, horizon, dyn, reward, logits):
    """Report the final prediction batch. Omit means for groups with no samples."""
    task_ids = metadata['task_id']
    success = metadata['success']
    full = metadata['valid_steps'] == horizon
    scores = logits.sigmoid()
    metrics = {}
    for task_id in task_ids.unique().tolist():
        rows = task_ids == task_id
        metrics[f'encoder/task-{task_id}_count'] = rows.sum()
        metrics[f'encoder/task-{task_id}_positive_count'] = (rows & success).sum()
    for group, mask in (('full', full), ('padded', ~full)):
        prefix = f'encoder/{group}'
        metrics[f'{prefix}_count'] = mask.sum()
        if mask.any():
            metrics[f'{prefix}_dyn_mse'] = dyn[mask].mean()
            metrics[f'{prefix}_reward_bce'] = reward[mask].mean()
        for label, rows in (('success', mask & success), ('failure', mask & ~success)):
            metrics[f'{prefix}_{label}_count'] = rows.sum()
            if rows.any():
                metrics[f'{prefix}_{label}_score'] = scores[rows].mean()
    return metrics


class TrainOnlineResRLKitchenWorkspace(BaseWorkspace):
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

    def setup_res_policy(self, base):
        """Build the trainable checkpoint components around a frozen Kitchen BC."""
        cfg = self.cfg
        train = cfg.training
        representation = cfg.res_policy.get('representation')
        if representation is not None and representation.mode != 'off':
            # resolve_task_language_shape populated the BC shapes from the language cache.
            validate_representation_layout(base, representation)
        obs_dim = base.obs_feature_dim * base.n_obs_steps
        self.res_policy = hydra.utils.instantiate(
            cfg.res_policy, obs_dim=obs_dim, action_dim=base.action_dim * base.n_action_steps).to(train.device)
        self.policy = SumPolicy(
            res_scale=self.res_policy.res_scale, base_obs_emb_dim=obs_dim, subtask_dim=0,
            action_dim=base.action_dim, n_action_steps=base.n_action_steps,
            base_policy=base, res_policy=self.res_policy)
        optimizers = self.res_policy.get_optimizer(train.policy_lr, train.q_lr)
        self.q_optimizer = optimizers['q_optimizer']
        self.actor_optimizer = optimizers['actor_optimizer']
        self.alpha_optimizer = optimizers['alpha_optimizer']
        self.encoder_optimizer = optimizers.get('encoder_optimizer')

    def run(self):
        cfg = self.cfg
        train = cfg.training
        task = cfg.online_task
        if min(train.n_envs, train.num_steps, train.training_freq, train.batch_size) < 1 or train.utd < 0:
            raise ValueError('Expected positive collection and batch sizes and nonnegative UTD')
        if train.num_steps % train.n_envs:
            raise ValueError('num_steps must be a multiple of n_envs for full-batch collection')
        tasks = select_kitchen_tasks(task.tasks, task.task_ids)
        task_ids = [spec.task_id for spec in tasks.values()]
        if len(task_ids) * train.n_envs_per_task != train.n_envs:
            raise ValueError('Expected one fixed group of training environments per active task')

        # Load the frozen BC and configure the residual actor and critics.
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
        self.setup_res_policy(base)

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
            replay = ResRLDenseEpisodeReplayBuffer(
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
            baseline = self._evaluate(eval_runner, base)
            record = {**baseline, 'info/chunk_step': 0, 'info/global_step': 0, 'info/global_update': 0}
            logger.log(record)
            wandb_run.log(record, step=0)
            obs = envs.reset()
            pending = [PendingEpisode() for _ in range(train.n_envs)]
            task_counts = {task_id: defaultdict(int) for task_id in task_ids}

            while self.global_step < train.num_steps:
                # Stop at the first full vector step reaching either global chunk boundary.
                next_train = (self.global_step // train.training_freq + 1) * train.training_freq
                next_eval = (self.global_step // train.eval_freq + 1) * train.eval_freq
                round_end = min(next_train, next_eval, train.num_steps)
                outcomes = defaultdict(list)
                self.policy.eval()
                while self.global_step < round_end:
                    tensors = {
                        key: torch.from_numpy(value).to(self.policy.device)
                        for key, value in obs.items()
                    }
                    proposal, obs_emb = self.policy.encode_obs(tensors)
                    base_actions = proposal['naction']
                    res_ratio = 1.0
                    if self.global_step < train.learning_start:
                        res_ratio = 0.0
                    elif train.prog_explore:
                        res_ratio = min((self.global_step + train.n_envs) / train.prog_explore, 1.0)
                    res_mask = torch.rand(train.n_envs, device=self.policy.device) >= res_ratio
                    result = self.policy.predict_train_action(base_actions, obs_emb, res_mask)
                    res_actions = result['res_naction_flat'].reshape_as(base_actions).cpu().numpy()
                    base_actions = base_actions.cpu().numpy()
                    latest_emb = obs_emb[:, -base.obs_feature_dim:].cpu().numpy()
                    obs, _, dones, infos = envs.step(result['action'].cpu().numpy())
                    for i, info in enumerate(infos):
                        task_id = int(info['task_id'][-1])
                        task_counts[task_id]['chunk_step'] += 1
                        task_counts[task_id]['control_steps'] += info['executed_action_steps']
                        self.control_steps += info['executed_action_steps']
                        pending[i].append(info['dense'], latest_emb[i], base_actions[i], res_actions[i])
                        if dones[i]:
                            success = bool(info['episode_success'][-1])
                            replay.add_episode(prepare_episode(
                                pending[i], base, train.batch_size, cfg.single_gamma, task_id, success))
                            outcomes[task_id].append(success)
                            self.num_episodes += 1
                            pending[i] = PendingEpisode()
                    self.global_step += train.n_envs
                    progress.update(train.n_envs)

                # Update from completed episodes. Carry fractional UTD across rounds.
                record = {'info/res_ratio': res_ratio}
                final = self.global_step == train.num_steps
                if self.global_step >= next_train or final:
                    target_updates = int(self.global_step * Decimal(str(train.utd)))
                    if self.num_episodes and self.global_step >= train.learning_start and target_updates > self.global_update:
                        record.update(self._update(replay, target_updates))

                if self.global_step >= next_eval or final:
                    record.update(self._evaluate(eval_runner, self.policy, baseline['test/mean_score']))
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
                # self.save_checkpoint(tag=f'step_{self.global_step}', use_thread=False)

    def _update_encoder(self, batch, metadata, *, log):
        policy = self.res_policy
        self.encoder_optimizer.zero_grad()
        dyn, reward, logits = policy.compute_encoder_losses(batch, metadata['success'])
        dyn_loss, reward_loss = dyn.mean(), reward.mean()
        loss = dyn_loss + reward_loss
        metrics = {}
        if log:
            shared = tuple(policy.encoder.parameters())
            for name, component in (('dyn', dyn_loss), ('reward', reward_loss)):
                # Measure each loss on the same graph before clipping, excluding both heads.
                grads = torch.autograd.grad(component, shared, retain_graph=True)
                metrics[f'loss/encoder_{name}_grad_norm'] = sum(g.square().sum() for g in grads).sqrt()
                metrics[f'loss/encoder_{name}_loss'] = component.detach()
            metrics['loss/encoder_loss'] = loss.detach()
            metrics.update(prediction_metrics(metadata, self.cfg.n_action_steps, dyn, reward, logits))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.prediction_parameters(), self.cfg.training.max_grad_norm)
        self.encoder_optimizer.step()
        return metrics

    def _update(self, replay, target_updates):
        train = self.cfg.training
        policy = self.res_policy
        policy.train()
        batch_size, policy_freq = train.batch_size, train.policy_freq
        predict = policy.representation_mode == 'predict'
        encoder_freq = train.encoder_freq if predict else 0
        if predict and (type(encoder_freq) is not int or encoder_freq < 1):
            raise ValueError('encoder_freq must be a positive integer')
        encoder_updates = 0
        metrics = {}
        for _ in tqdm.trange(target_updates - self.global_update, desc='Updating ResRL', leave=False,
                             disable=train.debug, mininterval=train.tqdm_interval_sec):
            # global_update counts completed Q steps across collection rounds and checkpoints.
            batch = None
            if predict and self.global_update % encoder_freq == 0:
                last_block = self.global_update + encoder_freq >= target_updates
                for i in range(encoder_freq):
                    batch, metadata = replay.sample_with_metadata(batch_size)
                    log = last_block and i + 1 == encoder_freq
                    metrics.update(self._update_encoder(batch, metadata, log=log))
                encoder_updates += encoder_freq
            # ScaleMRL shares one draw. With grouped prediction steps, draw RL batches separately.
            if batch is None or encoder_freq != 1:
                batch = replay.sample(batch_size)
            loss, info = policy.compute_critic_loss(batch)
            self.q_optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.critic_parameters(), train.max_grad_norm)
            self.q_optimizer.step()
            self.global_update += 1
            if self.global_update % policy_freq == 0:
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
            if self.global_update % train.target_freq == 0:
                policy.target_update()
        metrics.update({f'info/{key}': value for key, value in info.items()})
        metrics.update({'loss/critic_loss': loss.detach() / policy.num_qs, 'loss/q_grad_norm': norm,
                        'loss/alpha': policy.log_alpha.detach().exp()})
        record = {key: value.item() for key, value in metrics.items()}
        if predict:
            record['info/encoder_updates_this_round'] = encoder_updates
        return record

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
