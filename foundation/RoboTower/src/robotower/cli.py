"""Portable entry point. Importing this module never starts a simulator."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib


def runtime_lock():
    return json.loads(Path(__file__).with_name('runtime-lock.json').read_text())


def inspect_runtime(root):
    root = Path(root).expanduser().resolve()
    lock = runtime_lock()
    checks = []
    def add(name, ok, detail):
        checks.append({'check': name, 'passed': bool(ok), 'detail': detail})
    add('platform', sys.platform == 'linux' and platform.machine() == 'x86_64', platform.platform())
    add('python', sys.version_info[:2] == (3, 11), platform.python_version())
    for name, expected in lock['native_packages'].items():
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        add(name, version == expected, {'installed': version, 'required': expected})
    for name, entry in lock.get('native_source_packages', {}).items():
        directory = root / entry['path']
        metadata = directory / 'config/extension.toml'
        version = tomllib.loads(metadata.read_text())['package']['version'] if metadata.is_file() else None
        spec = importlib.util.find_spec(name)
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        add(name + '_source', version == entry['version'] and origin == directory / name / '__init__.py',
            {'version': version, 'required': entry['version'], 'origin': str(origin)})
    for command in ['git', 'nvidia-smi', 'vulkaninfo']:
        add(command, shutil.which(command) is not None, 'required executable')
    commit = None
    if (root / '.git').exists() and shutil.which('git'):
        probe = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                               text=True, capture_output=True, check=False)
        if probe.returncode == 0:
            commit = probe.stdout.strip()
        clean = subprocess.run(['git', '-C', str(root), 'diff', '--quiet', 'HEAD', '--',
                                'env', 'env_cfg', 'utils'], check=False).returncode == 0
        untracked = subprocess.run(['git', '-C', str(root), 'ls-files', '--others', '--exclude-standard',
                                    '--', 'env', 'env_cfg', 'utils'], text=True, capture_output=True, check=False)
        clean = clean and untracked.returncode == 0 and not untracked.stdout.strip()
        add('native_source_unmodified', clean, 'env/, env_cfg/ and utils/ must match the pinned revision')
    add('robodojo_revision', commit == lock['robodojo']['commit'],
        {'installed': commit, 'required': lock['robodojo']['commit']})
    for relative, expected in lock['submodules'].items():
        installed = None
        directory = root / relative
        if (directory / '.git').exists() and shutil.which('git'):
            probe = subprocess.run(['git', '-C', str(directory), 'rev-parse', 'HEAD'],
                                   capture_output=True, text=True, check=False)
            if probe.returncode == 0:
                installed = probe.stdout.strip()
            dirty = subprocess.run(['git', '-C', str(directory), 'status', '--porcelain',
                                    '--untracked-files=normal'], capture_output=True, text=True, check=False)
            add(relative + '_unmodified', dirty.returncode == 0 and not dirty.stdout.strip(),
                'pinned submodule must have no source modifications')
        add(relative, installed == expected, {'installed': installed, 'required': expected})
    curobo = importlib.util.find_spec('curobo')
    origin = Path(curobo.origin).resolve() if curobo and curobo.origin else None
    add('curobo_source', origin is not None and origin.is_relative_to(root / 'third_party/curobo'),
        'install cuRobo editable from the pinned submodule')
    for relative in ['env/environment/task_env.py', 'env/planner_manager/curobo_planner.py',
                     'env_cfg/robot/dual_x5.yml',
                     'Assets/Eval_Layout/RoboDojo/arx_x5/1/stack_blocks_0.json',
                     'Assets/Robots', 'Assets/Object', 'Assets/Material']:
        add(relative, (root / relative).exists(), 'required runtime file or asset directory')
    return {'passed': all(c['passed'] for c in checks), 'checks': checks,
            'gpu_simulation_started': False, 'release_validation': lock['native_release_validation']}


def run(args):
    root = args.robodojo_root.expanduser().resolve()
    report = inspect_runtime(root)
    if not report['passed']:
        print(json.dumps(report, indent=2), file=sys.stderr)
        return 2
    output = args.output.expanduser().resolve()
    source = output.with_name(output.name + '_source')
    if output.exists() or source.exists():
        raise ValueError('Use a new output path; existing episodes are never overwritten or reset')
    from robotower.gpu_binding import allocated_renderer
    binding = allocated_renderer()
    source.mkdir(parents=True)
    shutil.copytree(Path(__file__).parent, source / 'robotower',
                    ignore=shutil.ignore_patterns('__pycache__'))
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(source.rglob('*')) if p.is_file()}
    (source / 'sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
    (source / 'runtime.json').write_text(json.dumps({'lock': runtime_lock(), 'binding': binding,
        'preflight': report}, indent=2) + '\n')
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', min(8, os.cpu_count() or 1)))
    kit = (f'--/renderer/activeGpu={binding["vulkan_renderer_ordinal"]} '
           '--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false '
           '--/renderer/multiGpu/maxGpuCount=1 --/crashreporter/enabled=false '
           f'--/plugins/carb.tasking.plugin/threadCount={cpus} '
           f'--/plugins/omni.tbb.globalcontrol/maxThreadCount={cpus}')
    command = [sys.executable, '-u', '-m', 'robotower.run', '--output', str(output),
               '--mode', args.mode, '--layout', str(args.layout), '--device', 'cuda:0', '--kit_args', kit]
    if args.budget is not None:
        command += ['--budget', str(args.budget)]
    if args.headless:
        command.append('--headless')
    if args.audit_observation_boundary:
        command.append('--audit-observation-boundary')
    if getattr(args, 'acceptance_tail', False):
        command.append('--acceptance-tail')
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(source), str(root), env.get('PYTHONPATH', '')])
    result = subprocess.run(command, cwd=source, env=env, check=False)
    if result.returncode:
        return result.returncode
    if (output / 'error.json').exists():
        raise RuntimeError('Native error recorded; inspect output/error.json')
    expected = output / ('episode.json' if args.mode == 'stdio' else 'preview.json')
    if not expected.is_file():
        raise RuntimeError('Native process exited without required result artifacts')
    if args.mode == 'stdio':
        episode = json.loads(expected.read_text())
        if episode['status'] not in ('submitted', 'budget_exhausted'):
            raise RuntimeError('Episode did not finish normally; evidence has been retained')
        if not (output / 'score.json').is_file():
            raise RuntimeError('Terminal episode is missing evaluator score.json')
    return 0


def positive(value):
    number = int(value)
    if not 1 <= number <= 100:
        raise argparse.ArgumentTypeError('must be 1..100; standard episodes use 100')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description='RoboTower benchmark')
    commands = parser.add_subparsers(dest='command', required=True)
    doctor = commands.add_parser('doctor', help='Check runtime prerequisites without starting simulation')
    doctor.add_argument('--robodojo-root', type=Path, required=True)
    start = commands.add_parser('run', help='Start one new native episode')
    start.add_argument('--robodojo-root', type=Path, required=True)
    start.add_argument('--output', type=Path, required=True)
    start.add_argument('--budget', type=positive, default=100)
    start.add_argument('--layout', type=int, choices=(0, 1, 2), default=0)
    start.add_argument('--mode', choices=('stdio', 'preview'), default='stdio')
    start.add_argument('--headless', action='store_true')
    start.add_argument('--audit-observation-boundary', action='store_true')
    start.add_argument('--acceptance-tail', action='store_true', help='Record 10 s research tail; requires observation audit')
    args = parser.parse_args(argv)
    if args.command == 'doctor':
        report = inspect_runtime(args.robodojo_root)
        print(json.dumps(report, indent=2))
        return 0 if report['passed'] else 2
    if args.acceptance_tail and (not args.audit_observation_boundary or args.mode != 'stdio'):
        parser.error('--acceptance-tail requires stdio and --audit-observation-boundary')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
