"""Produce versioned experiment scorecards from audited AgentBenchmark episode directories."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'foundation/RoboTower/src')]
from agentbenchmark.experiment_scoring import PROTOCOL, progress_card
from agentbenchmark.process_credit import process_credit
from agentbenchmark.normalized_scoring import VERSION as SCORE_VERSION, score_100
from agentbenchmark.curling_rules import PER_PUCK_VERSION, PUSH_DISTANCE_VERSION
from agentbenchmark.export import read_scene
from agentbenchmark.contacts import replay_contacts
from agentbenchmark.evaluation import load_trace, evaluate


def main_score(card):
    if 'total_score' in card:
        return card['total_score'], 'points/100'
    return task_score(card)


def task_score(card):
    task, raw, progress = card['task'], card['raw_score'], card['progress']
    if task == 'cantilever':
        return raw * 100, 'cm'
    if task in ('mirror', 'bins', 'pendulums'):
        return card['components']['valid_seconds'] if progress else 0, 's'
    if task == 'push':
        return card['components']['inside_seconds'] if progress else 0, 's'
    units = {'tower': 'm', 'jenga': 'turns', 'rods': 'valid rods', 'rocker': 'items',
             'train': 'items', 'goalkeeper': 'saves', 'carry': 'successes'}
    if task in units:
        return raw if progress else 0, units[task]
    points = {'grocery': (11, 'units'), 'sweep': (24, 'steps'), 'curling': (9, 'points')}
    if task in points:
        scale, unit = points[task]
        return round(progress * scale), unit
    return progress, 'fraction'


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def same_contact_reading(task, key, recorded, recomputed):
    # Two architectures can differ in rounding the independently integrated
    # water volumes. Discrete scoring ticks and all rule flags stay exact.
    water_volumes = ('feed_ml', 'drained_ml', 'spilled_ml', 'mass_residual_ml')
    if task == 'bins' and key in water_volumes:
        if not all(isinstance(values, list) and len(values) == 2 for values in (recorded, recomputed)):
            return False
        return all(type(x) in (float, int) and type(y) in (float, int) and
                   math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=0., abs_tol=1e-9)
                   for x,y in zip(recorded, recomputed))
    return recorded == recomputed


def score_run(run, *, version=None, legacy_clock_receipt=None):
    def read(name):
        return json.loads((run / name).read_text())
    audit = read('run_audit.json')
    episode, launch = read('episode.json'), read('launch.json')
    manifest, result = read('trace_manifest.json'), read('score.json')
    scene = read_scene(run / 'input/task.json')
    required = {'native_started', 'native_trace', 'terminal_episode', 'trace_hash', 'score_recomputed'}
    if 'api_clock' in launch:
        required.add('api_clock_recomputed')
    if (audit['passed'] is not True or not required <= {x['check'] for x in audit['checks']} or
            not all(check['passed'] is True for check in audit['checks']) or
            episode['status'] not in ('submitted','budget_exhausted') or not episode['recording_completed'] or
            result['trace_source'] != 'native_capture' or
            manifest['source'] != 'native_capture' or launch['task'] != scene.task or result['task'] != scene.task):
        raise ValueError(f'{run}: incomplete or unaudited native episode')
    trace_file, contact_file = run / 'trace.json', run / 'contacts.jsonl.gz'
    scene_digest = file_sha256(run/'input/task.json')
    if scene_digest != launch['source_sha256']['input/task.json']:
        raise ValueError(f'{run}: scene hash mismatch')
    digest = file_sha256(trace_file)
    if digest != manifest['trace_sha256']:
        raise ValueError(f'{run}: trace hash mismatch')
    if (episode.get('unconfirmed_request') is not False or (run / 'pending_request.json').exists()
            or (run / 'error.json').exists()):
        raise ValueError(f'{run}: unresolved or failed episode')
    budget, used = episode['budget'], episode['used']
    clock = launch.get('api_clock')
    time_limit = clock is not None and episode['physics_steps'] == clock['deadline_steps']
    if legacy_clock_receipt is not None:
        # The reference-work-v1 trial recorded its verified deadline outside launch.json.
        proof = legacy_clock_receipt
        if (clock is not None or proof['task'] != scene.task or proof['seed'] != launch['seed']
                or proof['used'] != used or proof['action_budget'] != budget
                or not proof['clock']['passed'] or proof['clock']['termination'] != 'time_limit'
                or proof['clock']['decision_seconds'] != proof['planned_seconds']
                or any(proof[k] != file_sha256(run/f) for k,f in (
                    ('trace_sha256','trace.json'),('scene_sha256','input/task.json'),
                    ('contacts_sha256','contacts.jsonl.gz'),('score_sha256','score.json'),
                    ('apparatus_clock_sha256','apparatus_clock.json')))):
            raise ValueError('Historical clock proof does not match the archived episode')
        time_limit = episode['physics_steps'] == round(proof['planned_seconds']/launch['physics_dt'])
    if (type(budget) is not int or type(used) is not int or not 1 <= used <= budget <= 100
            or budget != launch['public_task']['budget']
            or (episode['status'] == 'budget_exhausted' and used != budget and not time_limit)
            or result.get('termination') != episode['status']):
        raise ValueError(f'{run}: inconsistent action budget or termination')
    if 'seed' in scene.parameters and launch['seed'] != scene.parameters['seed']:
        raise ValueError(f'{run}: launch seed differs from the recorded scene')
    if not {'score', 'unit'} <= result.keys():
        raise ValueError(f'{run}: missing recorded outcome')
    trace = load_trace(trace_file)
    if (trace.source != 'native_capture' or len(trace.frames) != manifest['frames'] or
            trace.dt != manifest['dt'] or trace.dt != launch['physics_dt'] or
            round(trace.decision_end / trace.dt) != manifest['decision_tick'] or
            manifest['decision_tick'] != episode['physics_steps']):
        raise ValueError(f'{run}: inconsistent physics capture')
    clock = run / 'apparatus_clock.json'
    contacts = replay_contacts(scene, trace, contact_file, clock)
    if contacts['frames'] != manifest['frames'] or contacts['coverage_complete'] is not True:
        raise ValueError(f'{run}: incomplete contact coverage')
    # The current percentage is independent of the native ring verdict. Replay the
    # archived ring rules for that verdict, including pre-per-puck captures.
    use_per_puck = scene.task == 'curling' and (version == PER_PUCK_VERSION or
                   (version in (None, PUSH_DISTANCE_VERSION) and 'eligible_pucks' in result))
    if version == PER_PUCK_VERSION and scene.task != 'curling':
        raise ValueError('Per-puck scoring requires a curling episode')
    replayed = evaluate(scene, trace, contacts, curling_per_puck=use_per_puck)
    # Archives predate a few diagnostic fields. Every shared outcome and original
    # contact measurement must still agree with a fresh reduction of the inputs.
    archived_rules = replayed
    if scene.task == 'curling' and ('eligible_pucks' in result) != use_per_puck:
        archived_rules = evaluate(scene, trace, contacts, curling_per_puck='eligible_pucks' in result)
    if scene.task == 'catch' and 'credited_green' not in result:
        # Earlier raw scores treated a dropped green as a whole-game violation.
        geometric_score = max(0, len(replayed['green_kept']) - len(replayed['red_caught']))
        archived_rules = {**replayed, 'score': geometric_score}
        if contacts['violations'] or contacts.get('missing_success_evidence'):
            archived_rules.update(score=0, success=False, state_only_score=geometric_score)
    if scene.task=='rods' and 'extracted_off_table' not in result:
        # The old rule counted any stable rod outside the aperture, including
        # rods lying off the table. Verify those original measurements as well.
        removed=replayed['stable_outside_rods']
        balls=scene.parameters['initial_balls']
        old_score=len(removed)*(balls-len(replayed['lost']))/balls if replayed['eligible'] else 0.
        archived_rules={**replayed,'removed':removed,'score':0. if contacts['violations'] else old_score}
        if contacts['violations']:
            archived_rules['state_only_score']=old_score
    changed = [k for k in result.keys() & archived_rules.keys() if result[k] != archived_rules[k]]
    if scene.task == 'curling' and 'pucks' in changed:
        # Only the final place of a geometric distance may vary across CPU architectures.
        def same_puck(a, b):
            x, y = a['distance_m'], b['distance_m']
            return (math.isfinite(x) and math.isfinite(y) and abs(x-y) <= max(math.ulp(x),math.ulp(y))
                    and {k:v for k,v in a.items() if k!='distance_m'} ==
                        {k:v for k,v in b.items() if k!='distance_m'})
        if len(result['pucks'])==len(archived_rules['pucks']) and all(
                same_puck(a,b) for a,b in zip(result['pucks'], archived_rules['pucks'])):
            changed.remove('pucks')
    changed += [f'contact_audit.{k}' for k,v in result['contact_audit'].items() if not same_contact_reading(scene.task, k, v, contacts.get(k))]
    if changed:
        raise ValueError(f'{run}: recorded and replayed outcome differ in {changed}')
    if scene.task == 'sweep' and 'pan_transferred_to_bin' not in contacts:
        from agentbenchmark.household_evaluation import sweep_transfers
        with gzip.open(contact_file, 'rt', encoding='utf-8') as stream:
            delivered = sweep_transfers(scene, trace, (json.loads(line) for line in stream))
        contacts['pan_transferred_to_bin'] = sorted(delivered)
    card = progress_card(scene, replayed, contacts)
    with gzip.open(contact_file, 'rb') as stream:
        card['process_credit'] = process_credit(scene, trace, map(json.loads, stream), replayed, contacts)
    with gzip.open(contact_file, 'rb') as stream:
        card['normalized'] = score_100(scene, trace, replayed, contacts, card, rows=map(json.loads,stream), version=version)
    card['total_score'] = card['normalized']['total']
    if archived_rules is not replayed:
        card['archived_raw_score']=result['score']
    card.update(seed=launch['seed'], action_budget=episode['budget'], termination=episode['status'],
                scene_sha256=scene_digest, score_sha256=file_sha256(run/'score.json'),
                trace_sha256=digest, contacts_sha256=file_sha256(contact_file))
    if clock.is_file():
        card['apparatus_clock_sha256'] = file_sha256(clock)
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--score-version', choices=('task100-v1', 'task100-v2', SCORE_VERSION, PER_PUCK_VERSION, PUSH_DISTANCE_VERSION))
    args = parser.parse_args()
    if args.output and any(args.output.resolve().is_relative_to(run.resolve()) for run in args.runs):
        parser.error('Store scorecards outside the sealed episodes')
    records = [score_run(run, version=args.score_version) for run in args.runs]
    versions = sorted({r['normalized']['version'] for r in records})
    content = json.dumps(dict(protocol=PROTOCOL, score_version=versions[0] if len(versions)==1 else versions, episodes=records), ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    if args.output is None:
        print(content, end='')
    else:
        args.output.write_text(content)


if __name__ == '__main__':
    main()
