"""Attach captured PNG bytes to native replies on the existing SSH channel."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'foundation/RoboTower/src')]
from agentbenchmark.remote_sensors import MAX_LINE, pack
from agentbenchmark.dynamic_registry import NAMES


def native_command(args):
    if args.task not in NAMES or type(args.seed) is not int or args.seed < 0:
        raise ValueError('Known task and nonnegative integer seed required')
    return [sys.executable, '-u', str(ROOT / 'scripts/run_native.py'),
            '--task', args.task, '--seed', str(args.seed), '--budget', '100', '--output', str(args.output),
            '--execute', '--headless']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=NAMES, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    command = native_command(args)
    # The native runner reads the SSH input directly. This wrapper never replays
    # or generates an action; only the outward observation stream is transformed.
    # Keep the inherited flock descriptor in the native child too: if this
    # image wrapper exits unexpectedly, the live simulator must still own it.
    process = subprocess.Popen(command, stdin=sys.stdin.buffer, stdout=subprocess.PIPE,
                               stderr=sys.stderr, close_fds=False)
    while line := process.stdout.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE or not line.endswith(b'\n'):
            raise ValueError('Incomplete native observation')
        envelope = pack(json.loads(line), args.task, args.output)
        encoded = json.dumps(envelope, ensure_ascii=False, allow_nan=False).encode() + b'\n'
        if len(encoded) > MAX_LINE:
            raise ValueError('Sensor envelope exceeds transport limit')
        sys.stdout.buffer.write(encoded)
        sys.stdout.buffer.flush()
    return process.wait()


if __name__ == '__main__':
    raise SystemExit(main())
