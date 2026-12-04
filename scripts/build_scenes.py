"""Export registered task scenes, parameters and optional geometry previews."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'foundation/RoboTower/src')]


def main():
    from agentbenchmark.dynamic_registry import NAMES, DYNAMIC_NAMES, HOUSEHOLD_NAMES, build
    from agentbenchmark.household_assets import write_household_scene
    from agentbenchmark.dynamic_assets import write_dynamic_scene
    from agentbenchmark.export import write_scene
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=list(NAMES))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [args.task] if args.task else list(NAMES)
    for task in tasks:
        scene = build(task, args.seed)
        writer = write_household_scene if task in HOUSEHOLD_NAMES else write_dynamic_scene if task in DYNAMIC_NAMES else write_scene
        writer(scene, args.output/f'{task}.usda')
        if args.preview:
            from agentbenchmark.preview import render
            render(scene, args.output/f'{task}.png')
        print(task, flush=True)
    files = {str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(args.output.rglob('*')) if p.is_file()}
    (args.output/'manifest.json').write_text(json.dumps({
        'tasks': tasks, 'seed': args.seed, 'files': files,
        'native_physics_started': False, 'scope': 'geometry export only'
    }, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
