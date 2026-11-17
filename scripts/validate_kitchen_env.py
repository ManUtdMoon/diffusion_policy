"""Probe installed Kitchen reset/step/render and concurrent independent processes.

Activate kitchen first. This script does not install or change the backend.
MUJOCO_EGL_DEVICE_ID is left untouched; --device-id passes sim.render(device_id=...).
"""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import time
import traceback
import xml.etree.ElementTree as ET


def worker(index, task, args, events, start):
    env = None
    try:
        import gym
        import mj_envs
        import mujoco_py
        import numpy as np
        from PIL import Image
        env = gym.make(task)
        env.seed(1000 + index)
        obs = env.reset()
        assert obs.shape == (72,) and np.isfinite(obs).all()
        assert env.action_space.shape == (9,)
        sim = env.unwrapped.sim
        def render():
            frame = sim.render(256, 256, camera_name=None, device_id=args.device_id)[::-1].copy()
            assert frame.shape == (256, 256, 3) and frame.dtype == np.uint8 and frame.std() > 1
            return frame
        first = render()
        Image.fromarray(first).save(Path(args.output) / f'{index:02d}_{task}.png')
        backend = mujoco_py.cymj.__file__
        renderer = None
        if 'linuxcpu' in backend:
            lib = ctypes.CDLL('libOSMesa.so.8')
            lib.glGetString.restype = ctypes.c_char_p
            lib.glGetString.argtypes = [ctypes.c_uint]
            renderer = lib.glGetString(0x1F01).decode()
        events.put(dict(kind='ready', index=index, pid=os.getpid(), task=task,
                        backend=backend, renderer=renderer,
                        cameras=list(sim.model.camera_names), obs_shape=list(obs.shape)))
        if not start.wait(args.timeout):
            raise TimeoutError('Start barrier timed out')
        before = time.perf_counter()
        physics_seconds = render_seconds = 0.
        resets, steps, endings, changed = 1, 0, [], False
        rng = np.random.default_rng(1000 + index)
        for episode in range(args.episodes):
            if episode:
                obs = env.reset()
                resets += 1
                assert np.isfinite(obs).all()
            for t in range(50):
                tic = time.perf_counter()
                obs, reward, done, info = env.step(rng.uniform(-0.15, 0.15, 9))
                physics_seconds += time.perf_counter() - tic
                assert obs.shape == (72,) and np.isfinite(obs).all() and np.isfinite(reward)
                assert 'solved' in info
                tic = time.perf_counter()
                frame = render()
                render_seconds += time.perf_counter() - tic
                changed |= bool(np.any(first != frame))
                steps += 1
                if done:
                    endings.append(dict(step=t+1, timeout=bool(info.get('TimeLimit.truncated', False))))
                    break
            else:
                raise AssertionError('No TimeLimit termination by step 50')
        assert changed
        events.put(dict(kind='done', index=index, pid=os.getpid(), task=task,
                        steps=steps, resets=resets, endings=endings,
                        seconds=time.perf_counter()-before,
                        physics_seconds=physics_seconds, render_seconds=render_seconds))
    except BaseException:
        events.put(dict(kind='error', index=index, traceback=traceback.format_exc()))
    finally:
        if env is not None:
            env.close()


def gpu_snapshot(pids):
    xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True)
    matches = []
    for index, gpu in enumerate(ET.fromstring(xml).findall('gpu')):
        for process in gpu.findall('./processes/process_info'):
            if int(process.findtext('pid')) in pids:
                matches.append(dict(gpu=index, uuid=gpu.findtext('uuid'),
                                    pid=int(process.findtext('pid')),
                                    type=process.findtext('type'), memory=process.findtext('used_memory')))
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-envs', type=int, default=5)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--device-id', type=int, default=-1)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    # Prevent each software renderer / BLAS runtime from creating a large pool.
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'LP_NUM_THREADS']:
        os.environ[name] = '1'
    from omegaconf import OmegaConf
    tasks = list(OmegaConf.load('zprl/config/task/kitchen_image.yaml').tasks)
    ctx = mp.get_context('spawn')
    events, start = ctx.Queue(), ctx.Event()
    processes = [ctx.Process(target=worker, args=(i, tasks[i % len(tasks)], args, events, start))
                 for i in range(args.n_envs)]
    report = dict(arguments=vars(args), ready=[], done=[], errors=[],
                  environment={key: os.environ.get(key) for key in
                               ['MUJOCO_GL', 'MUJOCO_EGL_DEVICE_ID', 'GPUS', 'CUDA_VISIBLE_DEVICES']})
    initial = time.perf_counter()
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + args.timeout
        while len(report['ready']) < args.n_envs:
            event = events.get(timeout=max(0.1, deadline-time.monotonic()))
            if event['kind'] == 'error':
                report['errors'].append(event)
                raise RuntimeError(event['traceback'])
            report['ready'].append(event)
        report['startup_seconds'] = time.perf_counter() - initial
        report['gpu_processes'] = gpu_snapshot({p.pid for p in processes})
        print('All environments ready:', len(report['ready']), 'GPU processes:', report['gpu_processes'], flush=True)
        run_start = time.perf_counter()
        start.set()
        deadline = time.monotonic() + args.timeout
        while len(report['done']) < args.n_envs:
            event = events.get(timeout=max(0.1, deadline-time.monotonic()))
            if event['kind'] == 'error':
                report['errors'].append(event)
                raise RuntimeError(event['traceback'])
            report['done'].append(event)
        report['rollout_seconds'] = time.perf_counter()-run_start
        report['total_steps'] = sum(x['steps'] for x in report['done'])
        report['steps_per_second'] = report['total_steps']/report['rollout_seconds']
        report['success'] = True
        print(json.dumps({key: report[key] for key in
                          ['success','total_steps','rollout_seconds','steps_per_second']}, indent=2))
    finally:
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
        report['exitcodes'] = [p.exitcode for p in processes]
        (Path(args.output) / 'report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
