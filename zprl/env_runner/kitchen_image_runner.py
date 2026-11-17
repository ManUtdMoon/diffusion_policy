import copy
from pathlib import Path

import gym
import numpy as np
import torch
import tqdm
from omegaconf import OmegaConf

from zprl.common.pytorch_util import dict_apply
from zprl.common.task_language import load_task_language
from zprl.env.kitchen.kitchen_image_wrapper import KitchenImageWrapper
from zprl.env_runner.base_image_runner import BaseImageRunner
from zprl.gym_util.async_vector_env import AsyncVectorEnv
from zprl.gym_util.multistep_wrapper import MultiStepWrapper
from zprl.policy.base_image_policy import BaseImagePolicy


class _KitchenEvalEnv(MultiStepWrapper):
    """Defer automatic resets until the runner schedules the next batch."""
    def set_episode(self, task_id, seed):
        self.reset_kwargs = dict(task_id=task_id, seed=seed)

    def reset(self):
        # AsyncVectorEnv also calls reset after done. Only a scheduled reset
        # should start another episode, with the requested task and seed.
        if self.reset_kwargs is not None:
            super().reset(**self.reset_kwargs)
            self.reset_kwargs = None
        return self._get_obs(self.n_obs_steps)


class KitchenImageRunner(BaseImageRunner):
    def __init__(self,
            output_dir,
            shape_meta,
            tasks,
            dataset_root='data_local/kitchen',
            lang_model='clip',
            embedding_dir=None,
            camera='default',
            n_envs=25,
            n_test=50,
            test_start_seed=10000,
            max_steps=75,
            success_required_steps=5,
            render_device_id=None,
            n_obs_steps=1,
            n_action_steps=5,
            tqdm_interval_sec=5.0,
        ):
        super().__init__(output_dir)
        assert n_test % n_envs == 0
        if OmegaConf.is_config(tasks):
            tasks = OmegaConf.to_container(tasks, resolve=True)
        self.tasks = dict(sorted(tasks.items(), key=lambda item: item[1]['task_id']))
        if OmegaConf.is_config(shape_meta):
            shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        shape_meta = copy.deepcopy(shape_meta)
        if embedding_dir is None:
            embedding_dir = Path(dataset_root).expanduser() / 'language_embeddings'
        _, language_manifest = load_task_language(embedding_dir, lang_model, self.tasks)
        shape_meta['obs']['lang_emb']['shape'] = [language_manifest['embedding_dim']]
        self.shape_meta = shape_meta
        self.n_envs = n_envs
        self.n_test = n_test
        self.test_start_seed = test_start_seed
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.tqdm_interval_sec = tqdm_interval_sec
        env_kwargs = dict(shape_meta=shape_meta, tasks=self.tasks,
                          dataset_root=dataset_root, lang_model=lang_model,
                          embedding_dir=embedding_dir, camera=camera,
                          max_steps=max_steps, success_required_steps=success_required_steps,
                          render_device_id=render_device_id)

        def env_fn():
            return _KitchenEvalEnv(
                KitchenImageWrapper(**env_kwargs),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps)

        def dummy_env_fn():
            # Declare spaces without creating a MuJoCo/EGL context in the parent.
            env = gym.Env()
            env.action_space = gym.spaces.Box(-1, 1, shape=(9,), dtype=np.float32)
            env.observation_space = gym.spaces.Dict({
                key: gym.spaces.Box(0 if key == 'image' else -np.inf,
                                    1 if key == 'image' else np.inf,
                                    shape=tuple(meta['shape']), dtype=np.float32)
                for key, meta in shape_meta['obs'].items()})
            return MultiStepWrapper(env, n_obs_steps=n_obs_steps,
                                    n_action_steps=n_action_steps)

        self.env = AsyncVectorEnv([env_fn] * self.n_envs,
                                  dummy_env_fn=dummy_env_fn, context='spawn')

    def run(self, policy: BaseImagePolicy):
        log_data = dict()
        total_successes = 0
        for task_name, task in self.tasks.items():
            task_successes = 0
            with tqdm.tqdm(total=self.n_test, desc=f'Eval {task_name}', leave=False,
                           mininterval=self.tqdm_interval_sec) as progress:
                for start in range(0, self.n_test, self.n_envs):
                    seeds = self.test_start_seed + start + np.arange(self.n_envs)
                    self.env.call_each('set_episode', kwargs_list=[
                        dict(task_id=task['task_id'], seed=int(seed)) for seed in seeds])
                    obs = self.env.reset()
                    policy.reset()
                    done = False
                    while not done:
                        obs_dict = dict_apply(obs, lambda value: torch.from_numpy(
                            value[:, :self.n_obs_steps]).to(device=policy.device))
                        with torch.no_grad():
                            action = policy.predict_action(obs_dict)['action']
                        action = action.detach().cpu().numpy()[
                            :, :self.n_action_steps]
                        obs, _, dones, infos = self.env.step(action)
                        done = bool(np.all(dones))
                    task_successes += sum(bool(info['episode_success'][-1]) for info in infos)
                    progress.update(self.n_envs)
            log_data[f'test/{task_name}_sr'] = task_successes / self.n_test
            total_successes += task_successes
        log_data['test/mean_score'] = total_successes / (len(self.tasks) * self.n_test)
        return log_data

    def close(self):
        self.env.close()
