import copy
import os
from pathlib import Path

import gym
from gym import spaces
import numpy as np
from omegaconf import OmegaConf

from zprl.common.task_language import load_task_language


# Requested device ID -> sim EGL index, measured on this host.
ID_MAP = {0: 1, 1: 0, 2: 2, 3: 3}


def select_kitchen_tasks(tasks, task_ids=None):
    """Select scheduled tasks in registry order, keeping the original IDs."""
    if task_ids is None:
        return tasks
    if isinstance(task_ids, int):
        task_ids = [task_ids]

    selected = {name: task for name, task in tasks.items() if task['task_id'] in task_ids}

    return selected


def kitchen_action_space():
    # Franka Kitchen position actuator limits. Checked against the installed
    # model below; also available to the runner without importing MuJoCo/EGL.
    return spaces.Box(
        np.array([-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -1.66, -2.9671, 0., 0.], dtype=np.float32),
        np.array([2.9671, 1.8326, 2.9671, 0., 2.9671, 2.1817, 2.9671, .04, .04], dtype=np.float32),
        dtype=np.float32)


def resolve_render_device_id(render_device_id=None):
    if render_device_id is None:
        render_device_id = os.environ.get('MUJOCO_EGL_DEVICE_ID', '0')
    return ID_MAP[int(render_device_id)]


class KitchenImageWrapper(gym.Env):
    def __init__(self,
            shape_meta,
            tasks,
            dataset_root='data_local/kitchen',
            lang_model='clip',
            embedding_dir=None,
            camera='default',
            seed=None,
            max_steps=75,
            success_required_steps=5,
            render_device_id=None,
            task_ids=None,
            track_task_completion=False,
        ):
        self.camera_name = None if camera == 'default' else camera
        if OmegaConf.is_config(tasks):
            tasks = OmegaConf.to_container(tasks, resolve=True)
        self.tasks = dict(sorted(copy.deepcopy(tasks).items(), key=lambda item: item[1]['task_id']))
        self.task_names = {task['task_id']: name for name, task in self.tasks.items()}
        active_tasks = select_kitchen_tasks(self.tasks, task_ids)
        self.task_ids = tuple(task['task_id'] for task in active_tasks.values())
        self.track_task_completion = track_task_completion
        if embedding_dir is None:
            embedding_dir = Path(dataset_root).expanduser() / 'language_embeddings'
        self.language_embeddings, self.language_manifest = load_task_language(
            embedding_dir, lang_model, self.tasks)
        if OmegaConf.is_config(shape_meta):
            shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        self.shape_meta = copy.deepcopy(shape_meta)
        obs_meta = self.shape_meta['obs']
        obs_meta['lang_emb']['shape'] = [self.language_manifest['embedding_dim']]
        self.height, self.width = obs_meta['image']['shape'][1:]
        self.action_space = kitchen_action_space()
        self.observation_space = spaces.Dict({
            key: spaces.Box(0 if key == 'image' else -np.inf,
                            1 if key == 'image' else np.inf,
                            shape=tuple(meta['shape']), dtype=np.float32)
            for key, meta in obs_meta.items()})
        self.max_steps = int(max_steps)
        self.success_required_steps = int(success_required_steps)
        self.egl_device_id = resolve_render_device_id(render_device_id)
        # Keep simulator imports out of offline dataset/config-only workflows.
        import mj_envs  # Register the installed Kitchen environments.
        from mujoco_py import MjRenderContextOffscreen

        specs = {task_id: copy.deepcopy(gym.spec(name))
                 for task_id, name in self.task_names.items()}
        spec = copy.deepcopy(next(iter(specs.values())))
        spec.max_episode_steps = self.max_steps
        self.env = spec.make(act_mode='pos', normalize_act=False)
        native = self.env.unwrapped
        bounds = native.sim.model.actuator_ctrlrange
        if (not np.array_equal(self.action_space.low, bounds[:, 0].astype(np.float32))
                or not np.array_equal(self.action_space.high, bounds[:, 1].astype(np.float32))):
            raise ValueError('Installed Kitchen actuator limits differ from the declared action space')
        # Preserve XML limit precision before the native position controller.
        native.action_space = spaces.Box(bounds[:, 0], bounds[:, 1], dtype=np.float64)
        self.task_templates = dict()
        self.task_goal_indices = {
            task_id: [native.obj[joint]['goal_adr'] for joint in task_spec._kwargs['goal']]
            for task_id, task_spec in specs.items()
        }
        for task_id, task_spec in specs.items():
            kwargs = task_spec._kwargs
            # Native set_goal(dict) runs before the first simulation step.
            goal = native.sim.model.qpos0[native.obj['dof_adrs']].copy()
            for joint, value in kwargs['goal'].items():
                goal[native.obj[joint]['goal_adr']] = value
            qpos = native.sim.model.key_qpos[1].copy()
            for joint, value in kwargs['obj_init'].items():
                qpos[native.obj[joint]['dof_adr']] = value
            self.task_templates[task_id] = dict(
                goal=goal, init_qpos=qpos, init_qvel=native.sim.model.key_qvel[1].copy(),
                interact_sid=native.sim.model.site_name2id(kwargs['interact_site']))

        # Initialize the free camera at a fixed keyframe, so its lookat does not
        # depend on whichever random task/layout is rendered first.
        native.sim.reset()
        native.sim.data.qpos[:] = native.sim.model.key_qpos[1]
        native.sim.forward()
        # The XML defaults to a 2560x1920 multisampled framebuffer per worker.
        # Allocate only the policy image size before creating GPU resources.
        native.sim.model.vis.global_.offwidth = self.width
        native.sim.model.vis.global_.offheight = self.height
        MjRenderContextOffscreen(native.sim, device_id=self.egl_device_id)
        self.task_id = None
        self.render_cache = None
        self.seed(seed)

    def seed(self, seed=None):
        sequence = np.random.SeedSequence(seed)
        self._seed = sequence.entropy
        task_seed, env_seed = sequence.spawn(2)
        self.np_random = np.random.default_rng(task_seed)
        self.env.seed(int(env_seed.generate_state(1)[0]))
        # RoboHive's Robot holds its own reference to the generator.
        self.env.unwrapped.robot.np_random = self.env.unwrapped.np_random
        return [self._seed]

    def reset(self, task_id=None, seed=None):
        # Native contact rejection depends on the preceding simulation state;
        # reseeding alone does not restore an episode's complete initial state.
        if seed is not None:
            self.seed(seed)
        if task_id is None:
            task_id = int(self.np_random.choice(self.task_ids))
        elif task_id not in self.task_ids:
            raise ValueError(f'Task {task_id} not active: ({self.task_ids})')
        self.task_id = task_id
        template = self.task_templates[task_id]
        native = self.env.unwrapped
        native.init_qpos[:] = template['init_qpos']
        native.init_qvel[:] = template['init_qvel']
        native.set_goal(template['goal'].copy(), int(template['interact_sid']))
        self.render_cache = None
        self.elapsed_steps = 0
        self.solved_steps = 0
        self.episode_success = False
        if self.track_task_completion:
            self.task_solved_steps = np.zeros(len(self.task_names), dtype=np.int64)
        return self.get_observation(self.env.reset())

    def get_observation(self, raw_obs):
        native = self.env.unwrapped
        frame = native.sim.render(self.width, self.height, camera_name=self.camera_name,
                                  device_id=self.egl_device_id)[::-1].copy()
        self.render_cache = frame
        return dict(image=np.moveaxis(frame, -1, 0).astype(np.float32) / 255,
                    robot_qpos=np.asarray(raw_obs[:9], dtype=np.float32).copy(),
                    lang_emb=self.language_embeddings[self.task_id].copy())

    def step(self, action):
        # Policy outputs physical joint targets after action unnormalization.
        # Keep controller arithmetic in the simulator's float64 precision.
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (9,) or not np.isfinite(action).all():
            raise ValueError('Expected nine finite absolute joint position targets')
        raw_obs, _, done, raw_info = self.env.step(action)
        obs = self.get_observation(raw_obs)
        self.elapsed_steps += 1
        solved = bool(raw_info['solved'])
        self.solved_steps += int(solved)
        self.episode_success = self.solved_steps >= self.success_required_steps
        reward = float(self.episode_success)
        info = dict(
            task_id=self.task_id, solved=solved, solved_steps=self.solved_steps,
            episode_success=self.episode_success, task_reward=reward)
        if self.track_task_completion:
            native = self.env.unwrapped
            positions = native.sim.data.qpos[native.obj['dof_adrs']]
            for index, task_id in enumerate(self.task_names):
                indices = self.task_goal_indices[task_id]
                goal = self.task_templates[task_id]['goal'][indices]
                solved = np.all(np.abs(positions[indices] - goal) <
                                0.15 * native.obj['dof_ranges'][indices])
                self.task_solved_steps[index] += int(solved)
            info['task_solved_steps'] = self.task_solved_steps.copy()
        if 'TimeLimit.truncated' in raw_info:
            info['TimeLimit.truncated'] = bool(raw_info['TimeLimit.truncated'])
        return obs, reward, done, info

    def render(self, mode='rgb_array'):
        return self.render_cache.copy()

    def close(self):
        if self.env is not None:
            native = self.env.unwrapped
            native.robot.close()
            # Break mujoco-py's sim/context reference cycle so native resources
            # can be freed when the simulator's last reference is released.
            for context in native.sim.render_contexts:
                context.sim = None
            native.sim.render_contexts.clear()
            native.robot.sim = None
            native.sim = None
            native.sim_obsd = None
            self.env.close()
            self.env = None
        self.render_cache = None


class KitchenEarlyStopWrapper(gym.Wrapper):
    """Apply inside MultiStepWrapper to stop at the first successful control step."""
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        if info['episode_success']:
            done = True
            info = info.copy()
            # Success takes precedence if it coincides with the time limit.
            info['TimeLimit.truncated'] = False
        return obs, reward, done, info
