"""Measure seed diversity and exact layout replay before physics starts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentbenchmark.dynamic_registry import NAMES, build


def layout_digest(task, seed):
    return authored_layout_digest(build(task, seed).to_dict())


def authored_layout_digest(layout):
    parameters = {key: value for key, value in layout['parameters'].items() if key != 'seed'}
    layout = {**layout, 'parameters': parameters}
    serialized = json.dumps(layout, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(serialized.encode()).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=256)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    results = {}
    for task in NAMES:
        hashes = [layout_digest(task, seed) for seed in range(args.count)]
        for seed in reversed(range(args.count)):
            if layout_digest(task, seed) != hashes[seed]:
                raise RuntimeError(f'{task} seed {seed} changed on replay')
        results[task] = dict(distinct_layouts=len(set(hashes)), exact_replays=len(hashes))
    print(json.dumps({
        'first_seed': 0, 'last_seed': args.count - 1,
        'scope': 'Authored scene before physics, including motion parameters. '
                 'The seed field is excluded. Replays run in reverse order.',
        'tasks': results,
    }, indent=2))


if __name__ == '__main__':
    main()
