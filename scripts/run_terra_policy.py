"""Run a Terra policy on one seeded task through a remote robot session."""
import argparse
import asyncio
import json
import os
import re
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'foundation/RoboTower/src')]
from agentbenchmark.dynamic_registry import NAMES
from agentbenchmark.native_policy import run
from robotower.policy_client import save
from scripts.remote_robot import add_remote_arguments, ssh_command


def attempt_config(args, task, folder):
    remote_output = args.remote_runs.rstrip('/') + '/' + folder.name
    remote_args = argparse.Namespace(**vars(args))
    remote_args.task, remote_args.remote_output = task, remote_output
    ssh_command(remote_args)  # Validate the complete launch before any process starts.
    command = [sys.executable, str(ROOT / 'scripts/remote_robot.py'), '--task', task,
               '--seed', str(args.seed), '--remote-output', remote_output, '--output', str(folder / 'sensors')]
    for name in ('remote_project', 'remote_python', 'remote_activate', 'remote_runs', 'gpu_lock', 'ssh_helper', 'ssh_host', 'ssh_port'):
        command.extend(['--' + name.replace('_', '-'), str(getattr(args, name))])
    wait = getattr(args, 'gpu_wait_seconds', 0)
    if wait:
        command.extend(['--gpu-wait-seconds', str(wait)])
    extra = getattr(args, 'extra_gpu_lock', None)
    if extra:
        command.extend(['--extra-gpu-lock', str(extra)])
    from agentbenchmark.curling_rules import stroke_mode
    return {'task': task, 'seed': args.seed, 'episode_id': folder.name, 'image_root': str(folder / 'sensors'),
            **({'curling_stroke_mode':stroke_mode()} if task == 'curling' else {}),
            'remote_project': args.remote_project, 'remote_output': remote_output, 'gpu_lock': args.gpu_lock,
            **({'gpu_wait_seconds': wait} if wait else {}),
            **({'extra_gpu_lock': str(extra)} if extra else {}),
            'robot_command': command}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode-id', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--experience', type=Path, help='Five-round curling pilot assignment')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', nargs=1, choices=NAMES, required=True)
    add_remote_arguments(parser)
    args = parser.parse_args()
    if args.seed < 0 or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', args.episode_id):
        raise ValueError('Nonnegative seed and safe episode identifier required')
    task = args.tasks[0]
    base = args.output.resolve()
    folder = base / 'runs' / args.episode_id
    config = attempt_config(args, task, folder)
    if args.experience is not None:
        config['experience'] = json.loads(args.experience.read_text())
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'config.json', config)
    state = {'task': task, 'seed': args.seed, 'episode_id': folder.name,
             'remote_project': config['remote_project'], 'remote_output': config['remote_output'],
             'local_output': str(folder), 'pid': os.getpid()}
    save(base / 'coordinator.json', {**state, 'status': 'running', 'completed': [], 'updated_unix': time.time()})
    result = asyncio.run(run(config, folder / 'policy'))
    # Wait for this owned transport's recording. The outer queue must archive
    # and validate it before invoking this entry point for another episode.
    finish = folder / 'sensors/remote_exit.json'
    began = time.monotonic()
    while not finish.exists() and time.monotonic() - began < 1200:
        time.sleep(10)
    remote_exit = json.loads(finish.read_text()) if finish.exists() else None
    record = {**state, 'result': result, 'remote_exit': remote_exit}
    save(folder / 'completion.json', record)
    complete = (not result.get('pending_action') and result['status'] in ('submitted', 'budget_exhausted')
                and remote_exit and remote_exit['exit'] == 0 and remote_exit['status'] == result['status'])
    save(base / 'coordinator.json', {**state,
        'status': 'attempts_finished' if complete else 'needs_inspection',
        'completed': [record], 'updated_unix': time.time()})
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
