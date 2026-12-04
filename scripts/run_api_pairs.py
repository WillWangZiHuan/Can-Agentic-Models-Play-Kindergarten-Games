"""Run v9 paired native episodes against Chat Completions compatible APIs."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import statistics
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'foundation/RoboTower/src')]
import httpx

from robotower.policy_io import RobotProcess
from agentbenchmark.api_policy import play
from agentbenchmark.dynamic_registry import NAMES
from scripts.score_experiments import score_run
from scripts.lossless_run_archive import pack_run


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def schedule(config):
    models, openings = config['models'], config['openings']
    if not models or not openings:
        raise ValueError('Specify models and openings')
    names = set()
    for model in models:
        name = model['label']
        url = urlsplit(model['base_url'])
        if (not name or name in names or not model['model'] or not model['provider'] or not model['tier']
                or url.username or url.password or url.query or url.fragment
                or not (url.scheme == 'https' and url.hostname or url.scheme == 'http' and url.hostname == '127.0.0.1')):
            raise ValueError('Invalid deployment metadata or endpoint')
        names.add(name)
        if set(model.get('options', {})) - {'temperature', 'reasoning_effort', 'max_completion_tokens', 'top_p',
                                           'seed', 'service_tier', 'thinking'}:
            raise ValueError('Unsupported API option')
    plan = []
    seen = set()
    for i, opening in enumerate(openings):
        task, seed = opening['task'], opening['seed']
        repeat, deadline = opening.get('repeat', 0), opening['deadline_steps']
        if opening.get('difficulty', 'default') != 'default':
            raise ValueError('The native launcher currently exposes the default task difficulty')
        if (task not in NAMES or any(type(v) is not int or v < 0 for v in (seed, repeat, deadline))
                or not deadline or (task, seed, repeat) in seen):
            raise ValueError('Invalid or duplicate opening')
        if task in ('mirror', 'bins', 'pendulums') and deadline != 4500:
            raise ValueError('These tasks have a fixed 18-second scoring horizon (4500 steps)')
        seen.add((task, seed, repeat))
        for arm in range(2):
            for j in range(len(models)):
                m = (i + j) % len(models)
                mode = ('paused', 'running')[(i + m + arm) % 2]
                plan.append(dict(opening=i, deployment=m, task=task, seed=seed, repeat=repeat,
                                 difficulty='default', deadline_steps=deadline, mode=mode))
    return plan


def summarize(plan, results):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in plan:
        groups[row['deployment'], row['task']][row['opening']][row['mode']] = None
    for row in results:
        groups[row['deployment'], row['task']][row['opening']][row['mode']] = row
    table = []
    for (deployment, task), pairs in groups.items():
        complete = []
        faults = mismatches = 0
        for pair in pairs.values():
            faults += sum(bool(r and 'failure' in r) for r in pair.values())
            if all(r and 'card' in r for r in pair.values()):
                if pair['paused']['initial_hash'] == pair['running']['initial_hash']:
                    complete.append(pair)
                else:
                    mismatches += 1
        item = dict(deployment=deployment, task=task, planned_pairs=len(pairs), completed_pairs=len(complete),
                    failed_runs=faults, mismatched_openings=mismatches)
        for mode in ('paused', 'running'):
            runs = [p[mode] for p in complete]
            success = [r['card']['complete'] for r in runs]
            durations = sorted(ns / 1e9 for r in runs for ns in r['rtt_ns'])
            item[mode] = dict(success_rate=statistics.mean(success) if success and None not in success else None,
                              successes=sum(success) if success and None not in success else None,
                              mean_calls=statistics.mean(len(r['rtt_ns']) for r in runs) if runs else None,
                              median_seconds=statistics.median(durations) if durations else None,
                              p90_seconds=durations[math.ceil(.9 * len(durations))-1] if durations else None)
        table.append(item)
    return table


def run_episode(row, model, directory, timeout, streaming, experience=None, frozen_scene=None, budget=100, render_mode="continuous",
                first_public_turn=None):
    directory.mkdir(exist_ok=experience is not None)
    episode = directory / 'native'
    command = [sys.executable, str(ROOT / 'scripts/run_native.py'), '--execute', '--headless',
               '--task', row['task'], '--seed', str(row['seed']), '--output', str(episode),
               '--api-clock', row['mode'], '--budget', str(budget)]
    command += ['--render-mode', render_mode]
    if row['deadline_steps'] is not None:
        command += ['--deadline-steps', str(row['deadline_steps'])]
    if frozen_scene is not None:
        command += ['--frozen-scene', str(frozen_scene), '--layout-sha256', row['layout_sha256']]
    trace_dir = directory / 'policy/native_trace/trace-api'
    (trace_dir / 'payloads').mkdir(parents=True)
    (trace_dir / 'responses').mkdir()
    headers = {'Content-Type': 'application/json'}
    key_env = model.get('key_env')
    anthropic = model.get('api') == 'anthropic_messages'
    if anthropic:
        headers.update({'x-api-key': os.environ[key_env], 'anthropic-version': model['api_version']})
    elif key_env:
        headers['Authorization'] = 'Bearer ' + os.environ[key_env]
    robot = RobotProcess(command, directory / 'native.stderr.log', timeout=7200, secret_env=key_env)
    try:
        with httpx.Client(base_url=model['base_url'], headers=headers, timeout=timeout) as client:
            with (directory / 'api.jsonl').open('x') as log:
                playback = play(client, robot, row['task'], model['model'], model.get('options', {}),
                                episode, row['deadline_steps'], log, streaming, trace_dir, experience,
                                preserve_tool_history=model.get('preserve_tool_history', False), anthropic=anthropic, budget=budget,
                                overlap_clock=row['mode'] == 'running' and not streaming,
                                **({'first_public_turn': first_public_turn} if first_public_turn is not None else {}))
    finally:
        robot.process.stdin.close()
        try:
            code = robot.process.wait(timeout=7200)
        finally:
            robot.close()
    if code:
        raise RuntimeError(f'Native evaluator exited with code {code}')
    card = score_run(episode)
    receipts = [json.loads(line) for line in (directory / 'api.jsonl').read_text().splitlines()]
    with (episode / 'events.jsonl').open() as stream:
        events = [v for line in stream if (v := json.loads(line))['event'] == 'api_clock']
    if not events or len(receipts) != len(events) or any(
            any(event[k] != receipt[k] for k in receipt) for receipt, event in zip(receipts, events)):
        raise ValueError('API receipts differ from the native clock journal')
    initial = json.loads((episode / 'initialization.json').read_text())['initial']
    fingerprint = hashlib.sha256(json.dumps([card['scene_sha256'], initial], sort_keys=True).encode()).hexdigest()
    outcome = dict(card=card, render_mode=render_mode, initial_hash=fingerprint, termination=events[-1]['termination'],
                   rtt_ns=[event['rtt_ns'] for event in events])
    if experience is not None:
        if render_mode == "continuous":
            videos = episode / 'videos'
            for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
                result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                         '-show_entries', 'stream=codec_name', '-of', 'csv=p=0',
                                         str(videos / f'{camera}.mp4')], text=True, capture_output=True, check=True)
                if not result.stdout.strip():
                    raise ValueError(f'The {camera} video has no readable stream')
        outcome.update(playback, clock_steps=sum(event['applied_steps'] for event in events))
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--archive-root', type=Path, help='Verified archive directory (default: <output>.archive beside the working output)')
    parser.add_argument('--execute', action='store_true', help='Start native physics and send API requests')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    plan = schedule(config)
    timeout = config.get('timeout_seconds', 300)
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        parser.error('timeout_seconds must be positive')
    streaming = config.get('stream', False)
    if type(streaming) is not bool:
        parser.error('stream must be true or false')
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    if args.output is None:
        parser.error('--execute requires a fresh --output directory')
    for m in config['models']:
        if m.get('key_env') and not os.environ.get(m['key_env']):
            parser.error('Missing configured API key environment variable')
    output = args.output.resolve()
    archive = args.archive_root.resolve() if args.archive_root else output.with_name(output.name + '.archive')
    if archive.is_relative_to(output) or output.is_relative_to(archive) or archive.exists():
        parser.error('--archive-root must be a fresh directory separate from --output')
    output.mkdir(parents=True, exist_ok=False)
    archive.mkdir(parents=True, exist_ok=False)
    write(output / 'plan.json', {'protocol': 'client_rtt_v9', 'config': config, 'runs': plan})
    shutil.copy2(output / 'plan.json', archive / 'plan.json')
    results = []
    for i, row in enumerate(plan):
        directory = output / f'run_{i:04d}'
        try:
            outcome = run_episode(row, config['models'][row['deployment']], directory, timeout, streaming)
        except Exception as error:
            outcome = dict(failure=type(error).__name__, detail=str(error))
        result = {**row, **outcome}
        write(directory / 'result.json', result)
        pack_run(directory, archive / directory.name)
        results.append(result)
        table = summarize(plan, results)
        for item in table:
            deployment = config['models'][item['deployment']]
            item.update({key: deployment[key] for key in ('label', 'model', 'provider', 'tier')})
            item['options'] = deployment.get('options', {})
        write(output / 'summary.json', table)
        write(archive / 'summary.json', table)
    return int(any(r['completed_pairs'] != r['planned_pairs'] for r in table))


if __name__ == '__main__':
    raise SystemExit(main())
