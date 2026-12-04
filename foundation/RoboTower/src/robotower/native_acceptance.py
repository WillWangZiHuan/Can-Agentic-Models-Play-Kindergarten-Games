"""Researcher-only acceptance capture and verification; never a policy tool.

Native capture is explicit. Verification imports no simulator and starts no GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

CASES = ('layout_0', 'layout_1', 'layout_2', 'final_submit', 'early_submit',
         'interrupted', 'stable_stack', 'held_airborne', 'robot_supported', 'slow_collapse')
PHYSICAL_CASES = CASES[6:]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def default_requests(case):
    # No inference, grasp guesses or object truth. Each wait advances one tick.
    if case.startswith('layout_'): return [{'op':'wait', 'physics_steps':1} for _ in range(100)]
    if case == 'final_submit': return [{'op':'wait', 'physics_steps':1} for _ in range(99)]+[{'op':'submit','reason':'Native acceptance complete'}]
    if case == 'early_submit': return [None, {'op':'wait','physics_steps':1}, {'op':'submit','reason':'Native acceptance complete'}]
    if case == 'interrupted': return [{'op':'wait','physics_steps':1}]
    raise ValueError('Physical scenes require a reviewed command JSONL; no fabricated grasp trajectory')


def validate_requests(case, requests, targets):
    from robotower.commands import validate_request
    if case not in CASES: raise ValueError('Unknown case')
    if not 1 <= len(requests) <= 100: raise ValueError('Require 1..100 sequential requests')
    if case in PHYSICAL_CASES:
        if not targets or len(set(targets)) != len(targets): raise ValueError('Specify distinct target material names')
        from robotower.layouts import inventory
        if not set(targets) <= {n for n, _, _ in inventory()}: raise ValueError('Unknown target material')
        for r in requests: validate_request(r)
        if requests[-1]['op'] != 'submit' or any(r['op']=='submit' for r in requests[:-1]):
            raise ValueError('Physical scene commands must end with exactly one submit')
        if not any(r['op'] in ('act','move','gripper') for r in requests):
            raise ValueError('A physical scene requires actual manipulation commands')
    elif requests != default_requests(case): raise ValueError('Lifecycle requests are fixed')


def capture(args):
    from robotower.policy_io import RobotProcess
    from robotower.observation import validate
    requests = ([json.loads(line) for line in args.requests.read_text().splitlines()]
                if args.requests else default_requests(args.case))
    targets = args.targets or []
    validate_requests(args.case, requests, targets)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    layout = int(args.case[-1]) if args.case.startswith('layout_') else 0
    native = output/'native'
    command = [sys.executable, '-m', 'robotower.cli', 'run', '--robodojo-root',
               str(args.robodojo_root.expanduser().resolve()), '--output', str(native),
               '--headless', '--budget', '100', '--layout', str(layout),
               '--audit-observation-boundary', '--acceptance-tail']
    manifest = {'schema':1, 'kind':'native_acceptance', 'case':args.case,
                'layout':layout, 'targets':targets, 'requests':requests,
                'model_calls':0, 'leaderboard_episode':False, 'command':command}
    write_json(output/'capture.json', manifest)
    robot = None
    try:
        robot = RobotProcess(command, output/'stderr.log', timeout=args.timeout)
        with (output/'wire.jsonl').open('w') as wire:
            def record(value):
                wire.write(json.dumps(value, allow_nan=False)+'\n'); wire.flush()
            ready = validate(robot.receive(), wire=True)
            if ready['state']['interactions'] != 0: raise ValueError('Not a fresh episode')
            record({'response':ready})
            for index, request in enumerate(requests, 1):
                # Persist intent before send. On timeout the request is unresolved, never retried.
                record({'index':index, 'request':request})
                response = validate(robot.send(request), wire=True)
                record({'index':index, 'response':response})
                if response['state']['interactions'] != index: raise ValueError('Interaction count mismatch')
                if response['state']['status'] != 'running' and index != len(requests):
                    raise ValueError('Unexpected early termination')
        # EOF intentionally exercises interrupted finalization for that case.
        robot.process.stdin.close()
        code = robot.process.wait(timeout=args.timeout)
        write_json(output/'process.json', {'returncode':code, 'pid':robot.process.pid, 'still_running':False})
    except BaseException as exc:
        write_json(output/'capture_error.json', {'type':type(exc).__name__, 'message':str(exc),
                   'unresolved_actions_must_not_be_replayed':True})
        raise
    finally:
        if robot:
            # Do not kill a possibly executing action, release an allocation or resume it.
            if not robot.process.stdin.closed:
                result = robot.close()
            else:
                result = {'pid':robot.process.pid,'returncode':robot.process.poll(),
                          'still_running':robot.process.poll() is None}
                robot.log.close()
                if not result['still_running']: robot.process.stdout.close()
            write_json(output/'process.json', result)
    from robotower.acceptance_checks import verify_case
    report = verify_case(output)
    write_json(output/'acceptance.json', report)
    return 0 if report['status']=='passed' else 2


def extend_evaluation_tail(env):
    """Research-only continuation after official evaluation, without control edits."""
    require_steps = round(3/env.dt)
    if env.evaluation_steps != require_steps or env.final_evaluation is None:
        raise ValueError('A completed official 3 s evaluation is required')
    if not env.evaluation_observer or not env.physics_observer:
        raise ValueError('Acceptance trace observers are required')
    for _ in range(round(7/env.dt)):
        env.sim_step(render=False)
        env.evaluation_steps += 1
        env.physics_observer()
        env.evaluation_observer(env.snapshot(), env.robot_bounds())


def verify_suite(root):
    from robotower.acceptance_checks import verify_case
    reports = {}
    for case in CASES:
        folder = root/case
        reports[case] = verify_case(folder, expected_case=case) if folder.exists() else {
            'status':'pending','checks':[], 'reason':'Native capture not present'}
    extents={arm:0. for arm in ('left_arm','right_arm')}
    for report in reports.values():
        for check in report.get('checks',[]):
            if check['check']=='camera_and_tcp_calibration' and check['status']=='passed':
                for arm,value in check['detail']['tcp_motion_extent_m'].items():
                    extents[arm]=max(extents[arm],value)
    motion={'status':'passed' if all(v>.01 for v in extents.values()) else 'pending',
            'tcp_motion_extent_m':extents,
            'requirement':'Each arm must exercise >10 mm TCP motion with passing native calibration samples'}
    states = {r['status'] for r in reports.values()} | {motion['status']}
    status = 'failed' if 'failed' in states else 'pending' if 'pending' in states else 'passed'
    return {'schema':1,'status':status,'native_acceptance_passed':status=='passed',
            'real_hardware_validated':False,'model_provider_validated':False,
            'leaderboard_episodes':0,'moving_calibration':motion,'cases':reports}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    run = sub.add_parser('capture', help='Explicitly start ONE fresh native acceptance episode')
    run.add_argument('--case', choices=CASES, required=True)
    run.add_argument('--robodojo-root', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--requests', type=Path, help='Reviewed physical-scene commands; no auto replay')
    run.add_argument('--targets', nargs='+')
    run.add_argument('--timeout', type=float, default=900)
    verify = sub.add_parser('verify', help='Read-only native evidence checks; never starts simulation')
    verify.add_argument('--suite', type=Path, required=True)
    verify.add_argument('--report', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'capture':
        if not 0 < args.timeout < float('inf'): p.error('timeout must be finite and positive')
        return capture(args)
    if args.report.exists(): raise ValueError('Use a new report path; retain earlier verification')
    report = verify_suite(args.suite.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, report)
    print(json.dumps({'status':report['status'],'report':str(args.report.resolve())}))
    return 0 if report['status']=='passed' else 2


if __name__ == '__main__': raise SystemExit(main())
