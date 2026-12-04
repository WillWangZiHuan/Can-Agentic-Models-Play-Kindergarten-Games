"""Trusted SSH JSONL channel carrying each reply and its three captured PNGs."""
import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'foundation/RoboTower/src')]
from agentbenchmark.remote_sensors import MAX_LINE, unpack
from agentbenchmark.dynamic_registry import NAMES


def absolute_remote(value):
    path = PurePosixPath(value)
    if not path.is_absolute() or '..' in path.parts or path == PurePosixPath('/'):
        raise ValueError('Explicit absolute remote path required')
    return path


def add_remote_arguments(parser):
    parser.add_argument('--remote-project', required=True)
    parser.add_argument('--remote-python', required=True)
    parser.add_argument('--remote-activate', required=True)
    parser.add_argument('--remote-runs', required=True)
    parser.add_argument('--gpu-lock', required=True)
    parser.add_argument('--gpu-wait-seconds', type=int, default=0)
    parser.add_argument('--extra-gpu-lock', help='Acquire this lock after the primary lock for a high-memory scene')
    parser.add_argument('--ssh-helper', type=Path, required=True)
    parser.add_argument('--ssh-host', required=True)
    parser.add_argument('--ssh-port', type=int, required=True)


def ssh_command(args):
    project, python, activate, runs, output = (
        absolute_remote(value) for value in (args.remote_project, args.remote_python,
        args.remote_activate, args.remote_runs, args.remote_output))
    if output.parent != runs or output.is_relative_to(project):
        raise ValueError('Episode must be a direct child of the new run root, outside the project')
    if args.task not in NAMES or type(args.seed) is not int or args.seed < 0:
        raise ValueError('Known task and nonnegative integer seed required')
    if not 1 <= args.ssh_port <= 65535 or args.ssh_host.startswith('-'):
        raise ValueError('Invalid SSH endpoint')
    lock = absolute_remote(args.gpu_lock)
    wait = getattr(args, 'gpu_wait_seconds', 0)
    if type(wait) is not int or wait < 0:
        raise ValueError('GPU queue wait must be a nonnegative number of seconds')
    lock_option = ['-w', str(wait)] if wait else ['-n']
    locks = ['flock', *lock_option, '-E', '75', str(lock)]
    extra = getattr(args, 'extra_gpu_lock', None)
    if extra:
        secondary = absolute_remote(extra)
        if secondary == lock:
            raise ValueError('GPU lane locks must be distinct')
        locks.extend(['flock', *lock_option, '-E', '75', str(secondary)])
    native = [*locks, str(python), '-u', str(project / 'scripts/stream_native.py'),
              '--task', args.task, '--seed', str(args.seed), '--output', str(output)]
    if args.task == 'curling':
        from agentbenchmark.curling_rules import stroke_mode
        native = ['env', 'CURLING_STROKE_MODE=' + stroke_mode(), *native]
    script = ('set -e\nsource ' + shlex.quote(str(activate)) + '\ncd ' + shlex.quote(str(project))
              + '\nexec ' + shlex.join(native))
    return [str(args.ssh_helper.resolve()), 'ssh', '-p', str(args.ssh_port), args.ssh_host,
            shlex.join(['bash', '-lc', script])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=NAMES, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--remote-output', required=True)
    parser.add_argument('--output', type=Path, required=True)
    add_remote_arguments(parser)
    args = parser.parse_args()
    command = ssh_command(args)
    args.output.mkdir(parents=True, exist_ok=False)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr)

    def receive():
        line = process.stdout.readline(MAX_LINE + 1)
        if len(line) > MAX_LINE or not line.endswith(b'\n'):
            raise RuntimeError('Remote reply missing; do not replay')
        envelope = json.loads(line)
        packet = unpack(envelope, args.task, args.remote_output, args.output)
        step = packet['state']['interactions']
        (args.output / f'{step:03d}.remote.json').write_text(json.dumps(envelope['observation'], ensure_ascii=False) + '\n')
        print(json.dumps(packet, ensure_ascii=False, allow_nan=False), flush=True)
        return packet['state']['status']

    status = 'initializing'
    try:
        status = receive()
        for line in sys.stdin:
            if status != 'running':
                break
            process.stdin.write(line.encode()); process.stdin.flush()
            status = receive()
            if status != 'running':
                break
    finally:
        process.stdin.close()
        code = process.wait(timeout=1200)
        result = {'exit': code, 'status': status}
        if code == 75 and status == 'initializing':
            result.update(status='not_started', reason='gpu_lock_unavailable')
        (args.output / 'remote_exit.json').write_text(json.dumps(result) + '\n')
        if code:
            raise SystemExit(code)


if __name__ == '__main__':
    main()
