"""Convert Kitchen velocity demonstrations to absolute joint position targets.

Run from the repository root in the kitchen environment. Original pickles are
read-only. Each derived pickle is published only after controller and rollout
checks pass; existing outputs are never overwritten. No rendering is required.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile

import numpy as np
from omegaconf import OmegaConf


def controller_spec(env):
    actuators = sorted(
        [a for name, device in env.robot.robot_config.items()
         if name != 'default_robot' for a in device['actuator']],
        key=lambda a: a['sim_id'])
    if (len(actuators) != 9 or [a['sim_id'] for a in actuators] != list(range(9))
            or any(a['data_type'] != 'qpos' for a in actuators)):
        raise ValueError('Expected nine joint position actuators')
    positions = np.asarray([a['pos_range'] for a in actuators])
    np.testing.assert_array_equal(positions, env.sim.model.actuator_ctrlrange)
    return dict(dt=float(env.dt), timestep=float(env.sim.model.opt.timestep),
                frame_skip=int(env.frame_skip),
                actuators=[dict(name=a['name'], sim_id=int(a['sim_id']),
                                data_id=int(a['data_id']), pos_range=list(a['pos_range']),
                                vel_range=list(a['vel_range'])) for a in actuators])


def convert_actions(episode, spec):
    actions = np.asarray(episode['actions'], dtype=np.float64)
    before = np.asarray(episode['env_infos']['env_state']['qpos'])
    after = np.asarray(episode['env_infos']['obs_dict']['qpos'])
    if (actions.ndim != 2 or actions.shape[1] != 9 or len(actions) == 0
            or before.shape != after.shape or len(before) != len(actions)
            or not np.isfinite(actions).all() or not np.isfinite(before).all()):
        raise ValueError('Invalid action or state trajectory')
    np.testing.assert_allclose(before[0], episode['init_state_dict']['qpos'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(before[1:], after[:-1], atol=1e-12, rtol=0)
    ids = [a['data_id'] for a in spec['actuators']]
    pos = np.asarray([a['pos_range'] for a in spec['actuators']])
    vel = np.asarray([a['vel_range'] for a in spec['actuators']])
    velocity = vel.mean(axis=1) + np.clip(actions, -1, 1) * np.diff(vel, axis=1).ravel() / 2
    return np.clip(before[:, ids] + spec['dt'] * velocity, pos[:, 0], pos[:, 1])


def restore(env, state, step=0):
    # Clear controls and solver state as well as qpos/qvel. The pickle does not
    # store warm starts, so both branches start from the same clean simulator.
    env.sim.reset()
    env.set_env_state(state)
    for key in ('mocap_pos', 'mocap_quat'):
        if state.get(key) is not None:
            getattr(env.sim.data, key)[:] = state[key]
    env.sim.data.time = step * env.dt
    env.sim.forward()
    env.env_timestep = step
    env.env_state_dict = env.get_env_state().copy()


def state_at(episode, step):
    return {key: value[step] for key, value in episode['env_infos']['env_state'].items()}


def processed(env, action):
    return env.robot.process_actuator(
        np.clip(action, env.action_space.low, env.action_space.high), env.dt,
        normalized=env.normalize_act)


def error_stats(delta):
    delta = np.abs(np.asarray(delta))
    return dict(max=float(delta.max()), rms=float(np.sqrt(np.mean(delta ** 2))),
                p99=float(np.quantile(delta, .99)))


def replay(vel_env, abs_env, episode, targets, dtype):
    for env in (vel_env, abs_env):
        restore(env, episode['init_state_dict'])
    qpos, qvel, controls, reference = [], [], [], []
    solved = [0, 0]
    for step, (action, target) in enumerate(zip(episode['actions'], targets)):
        _, _, _, vi = vel_env.step(np.asarray(action, dtype=dtype))
        # Policy outputs are float32; perform native position-controller math
        # in MuJoCo's float64 precision after quantizing the input if requested.
        _, _, _, ai = abs_env.step(np.asarray(target, dtype=dtype).astype(np.float64))
        qpos.append(vel_env.sim.data.qpos.copy() - abs_env.sim.data.qpos)
        qvel.append(vel_env.sim.data.qvel.copy() - abs_env.sim.data.qvel)
        controls.append(vel_env.last_ctrl - abs_env.last_ctrl)
        reference.append(vel_env.sim.data.qpos.copy() - episode['env_infos']['obs_dict']['qpos'][step])
        solved[0] += int(vi['solved'])
        solved[1] += int(ai['solved'])
    qpos, qvel = np.asarray(qpos), np.asarray(qvel)
    ids = vel_env.robot_dofs
    other = np.setdiff1d(np.arange(vel_env.sim.model.nq), ids)
    return dict(qpos=error_stats(qpos), qvel=error_stats(qvel),
                robot_qpos=error_stats(qpos[:, ids]), object_qpos=error_stats(qpos[:, other]),
                ctrl=error_stats(controls), vel_vs_recorded_qpos=error_stats(reference),
                abs_vs_recorded_qpos=error_stats(np.asarray(reference) - qpos),
                solved_steps=solved, recorded_solved_steps=int(np.sum(episode['env_infos']['solved'])),
                first_qpos_difference_step=next(
                    (int(i) for i, d in enumerate(qpos) if np.max(np.abs(d)) > 1e-6), None))


def validate(vel_env, abs_env, episodes, targets, args):
    rows = []
    ctrl_error = single_qpos = single_qvel = 0.
    for index, (episode, target) in enumerate(zip(episodes, targets)):
        # Check every converted control against both native controller paths.
        for step, (action, absolute) in enumerate(zip(episode['actions'], target)):
            for env in (vel_env, abs_env):
                env.sim.data.qpos[:] = episode['env_infos']['env_state']['qpos'][step]
            vc, ac = processed(vel_env, action), processed(abs_env, absolute)
            ctrl_error = max(ctrl_error, float(np.max(np.abs(vc - absolute))),
                             float(np.max(np.abs(vc - ac))))
            np.testing.assert_allclose(vc, absolute, atol=1e-12, rtol=0)
            # Gym's float32 action-space bounds can round a position limit.
            np.testing.assert_allclose(vc, ac, atol=2e-7, rtol=0)
            if index < args.single_step_episodes:
                for env in (vel_env, abs_env):
                    restore(env, state_at(episode, step), step)
                vel_env.step(action)
                abs_env.step(absolute)
                single_qpos = max(single_qpos, float(np.max(np.abs(
                    vel_env.sim.data.qpos - abs_env.sim.data.qpos))))
                single_qvel = max(single_qvel, float(np.max(np.abs(
                    vel_env.sim.data.qvel - abs_env.sim.data.qvel))))
        if args.replay_episodes < 0 or index < args.replay_episodes:
            row = dict(episode=index, steps=len(target))
            for dtype in (np.float64, np.float32):
                row[np.dtype(dtype).name] = replay(vel_env, abs_env, episode, target, dtype)
            rows.append(row)
        if (index + 1) % 25 == 0:
            maxima = {d: max(r[d]['qpos']['max'] for r in rows)
                      for d in ('float64', 'float32')} if rows else {}
            print(f'  checked {index + 1}/{len(episodes)} episodes; qpos max {maxima}', flush=True)
    result = dict(controller_max_error=ctrl_error,
                single_step_qpos_max=single_qpos, single_step_qvel_max=single_qvel,
                episodes=len(episodes), steps=sum(len(t) for t in targets), replays=rows)
    set_validation_status(result, args)
    return result


def set_validation_status(result, args):
    # The source and converted pickles are float64. Input quantization is a
    # separate sensitivity diagnostic, not the conversion-equivalence test.
    for dtype in ('float64', 'float32'):
        result[dtype + '_within_tolerance'] = bool(result['replays']) and all(
            r[dtype]['qpos']['max'] <= args.qpos_atol
            and r[dtype]['qvel']['max'] <= args.qvel_atol
            and r[dtype]['solved_steps'][0] == r[dtype]['solved_steps'][1]
            for r in result['replays'])
        rows = [r[dtype] for r in result['replays']]
        weights = [r['steps'] for r in result['replays']]
        result[dtype + '_summary'] = dict(
            qpos_max=max(r['qpos']['max'] for r in rows),
            qvel_max=max(r['qvel']['max'] for r in rows),
            qpos_rms=float(np.sqrt(np.average([r['qpos']['rms'] ** 2 for r in rows], weights=weights))),
            qvel_rms=float(np.sqrt(np.average([r['qvel']['rms'] ** 2 for r in rows], weights=weights))),
            solved_steps_mismatches=sum(r['solved_steps'][0] != r['solved_steps'][1] for r in rows),
            strict_outlier_episodes=[r['episode'] for r in result['replays']
                                    if r[dtype]['qpos']['max'] > args.qpos_atol
                                    or r[dtype]['qvel']['max'] > args.qvel_atol])
    # Contact can amplify roundoff in a few trajectories. Preserve pointwise
    # failures in the report; publication requires strict local equivalence,
    # small aggregate trajectory error, and identical solved-step counts.
    summary = result['float64_summary']
    result['passed'] = (result['controller_max_error'] <= 1e-12
                        and result['single_step_qpos_max'] <= 1e-6
                        and result['single_step_qvel_max'] <= 1e-5
                        and summary['qpos_rms'] <= args.qpos_atol
                        and summary['qvel_rms'] <= args.qvel_atol
                        and summary['solved_steps_mismatches'] == 0)
    result['acceptance'] = dict(controller_max=1e-12, single_step_qpos_max=1e-6,
                                single_step_qvel_max=1e-5, rollout_qpos_rms=args.qpos_atol,
                                rollout_qvel_rms=args.qvel_atol, solved_steps_mismatches=0,
                                dtype='float64')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='zprl/config/task/kitchen_image.yaml')
    parser.add_argument('--dataset-root')
    parser.add_argument('--camera')
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--report-dir', default='data/diagnostics/kitchen_abs')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--reuse-validation-dir',
                        help='Reuse reports after checking source and controller fingerprints.')
    parser.add_argument('--replay-episodes', type=int, default=-1,
                        help='Per task; -1 checks all episodes.')
    parser.add_argument('--single-step-episodes', type=int, default=5)
    parser.add_argument('--qpos-atol', type=float, default=1e-3,
                        help='Aggregate float64 rollout RMS limit; also reports pointwise outliers.')
    parser.add_argument('--qvel-atol', type=float, default=1e-2)
    args = parser.parse_args()
    if args.replay_episodes == 0 or args.replay_episodes < -1 or args.single_step_episodes < 1:
        parser.error('Require at least one replay and single-step episode')
    cfg = OmegaConf.load(args.config)
    directory = Path(args.dataset_root or cfg.dataset_root) / (args.camera or cfg.camera)
    names = args.tasks or list(cfg.tasks)
    if not set(names) <= set(cfg.tasks):
        parser.error('Unknown task name')
    import gym
    import mj_envs

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    # Refuse overwrites before starting expensive validation.
    for name in names:
        if not args.validate_only and (directory / f'{name}_abs.pickle').exists():
            raise FileExistsError(directory / f'{name}_abs.pickle')
    source_root = Path(mj_envs.__file__).resolve().parent.parent
    revision = subprocess.check_output(['git', '-C', str(source_root), 'rev-parse', 'HEAD'], text=True).strip()
    controller_files = [source_root / p for p in (
        'mj_envs/robot/robot.py', 'mj_envs/envs/env_base.py',
        'mj_envs/envs/relay_kitchen/kitchen_multitask_v2.py',
        'mj_envs/envs/relay_kitchen/assets/franka_kitchen.config',
        'mj_envs/sims/franka_sim/assets/actuator0.xml',
        'mj_envs/sims/franka_sim/assets/gripper_actuator0.xml')]
    failures = []
    for name in names:
        source = directory / f'{name}.pickle'
        destination = directory / f'{name}_abs.pickle'
        print(f'{name}: reading {source}', flush=True)
        fingerprint = sha256(source)
        with source.open('rb') as f:
            episodes = pickle.load(f)
        vel_wrapper = gym.make(name)
        abs_wrapper = gym.make(name, act_mode='pos', normalize_act=False)
        vel_env, abs_env = vel_wrapper.unwrapped, abs_wrapper.unwrapped
        # Preserve exact XML limits instead of rounding them through Gym's
        # float32 Box before the position controller receives the command.
        bounds = abs_env.sim.model.actuator_ctrlrange
        abs_env.action_space = gym.spaces.Box(bounds[:, 0], bounds[:, 1], dtype=np.float64)
        try:
            spec = controller_spec(vel_env)
            assert spec == controller_spec(abs_env)
            targets = [convert_actions(e, spec) for e in episodes]
            report = dict(source=str(source.resolve()), source_sha256=fingerprint,
                          destination=str(destination.resolve()), representation='absolute_joint_position',
                          arguments=vars(args), controller=spec, robohive_revision=revision,
                          controller_sha256={str(p.relative_to(source_root)): sha256(p) for p in controller_files})
            if args.reuse_validation_dir is None:
                report['validation'] = validate(vel_env, abs_env, episodes, targets, args)
            else:
                previous_path = Path(args.reuse_validation_dir) / f'{name}.json'
                previous = json.loads(previous_path.read_text())
                for key in ('source_sha256', 'representation', 'controller', 'controller_sha256'):
                    if previous[key] != report[key]:
                        raise ValueError(f'Validation report {key} mismatch: {previous_path}')
                validation = previous['validation']
                expected = len(episodes) if args.replay_episodes < 0 else min(args.replay_episodes, len(episodes))
                if (validation['episodes'] != len(episodes)
                        or validation['steps'] != sum(len(t) for t in targets)
                        or len(validation['replays']) < expected
                        or previous['arguments']['single_step_episodes'] < args.single_step_episodes):
                    raise ValueError('Insufficient validation report coverage')
                report['validation'] = validation
                for row in validation['replays']:
                    row['steps'] = len(targets[row['episode']])
                report['reused_validation_report'] = str(previous_path.resolve())
                report['reused_validation_sha256'] = sha256(previous_path)
                set_validation_status(validation, args)
            report_path = report_dir / f'{name}.json'
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            if args.validate_only:
                if not report['validation']['passed']:
                    failures.append(name)
                print(f'{name}: validation passed={report["validation"]["passed"]}', flush=True)
                continue
            if not report['validation']['passed']:
                raise RuntimeError(f'Rollout validation failed; see {report_path}. No pickle written.')
            for episode, target in zip(episodes, targets):
                episode['actions'] = target
            # Stage on the same filesystem, then publish without replacing files.
            with tempfile.NamedTemporaryFile(dir=directory, prefix=f'.{name}_abs-', delete=False) as f:
                temporary = Path(f.name)
                try:
                    pickle.dump(episodes, f, protocol=pickle.HIGHEST_PROTOCOL)
                    f.flush()
                    os.fsync(f.fileno())
                    os.link(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
            report['output_sha256'] = sha256(destination)
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(f'{name}: validated and wrote {destination}', flush=True)
        finally:
            vel_wrapper.close()
            abs_wrapper.close()
        del episodes, targets
    if failures:
        raise RuntimeError(f'Rollout tolerance exceeded: {failures}; see {report_dir}')


if __name__ == '__main__':
    main()
