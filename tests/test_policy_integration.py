"""CPU entry-chain acceptance: tasks, seeds, scoped start and immutable RGB."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
from PIL import Image

from scripts.run_terra_policy import attempt_config
from scripts.remote_robot import ssh_command
from scripts.stream_native import native_command
from agentbenchmark.dynamic_registry import NAMES
from agentbenchmark.policy_prompt import START_TASKS
from agentbenchmark.remote_sensors import pack, unpack
from agentbenchmark.observation import calibration
from agentbenchmark.native_policy import run
from test_session import PhysicsFixture

ROOT = Path(__file__).resolve().parents[1]


def launch_args(tmp_path, seed=19):
    return argparse.Namespace(seed=seed, remote_project='/root/frozen project',
        remote_python='/root/runtime/bin/python', remote_activate='/root/runtime/activate.sh',
        remote_runs='/dev/shm/agentbenchmark_eval_20261114', ssh_helper=tmp_path/'ssh-helper',
        gpu_lock='/dev/shm/agentbenchmark_eval_20261114_gpu.lock',
        ssh_host='root@example.invalid', ssh_port=47278)


@pytest.mark.parametrize(('task','mode'),[(task,None) for task in NAMES if task != 'curling'] +
                         [('curling','hand'),('curling','pusher'),('curling','hand_only')])
def test_seed_and_task_reach_native_launcher_without_gpu(task,mode,tmp_path,monkeypatch):
    if mode:
        monkeypatch.setenv('CURLING_STROKE_MODE',mode)
    args = launch_args(tmp_path)
    folder = tmp_path / (task + '_001')
    config = attempt_config(args, task, folder)
    assert config['seed'] == 19
    if mode:
        assert config['curling_stroke_mode'] == mode
    # Parse exactly the host command, then the quoted remote bash command.
    tokens = config['robot_command'][2:]
    parsed = dict(zip(tokens[::2], tokens[1::2]))
    remote = argparse.Namespace(**{k[2:].replace('-', '_'): v for k,v in parsed.items()})
    remote.seed = int(remote.seed); remote.ssh_port = int(remote.ssh_port)
    remote.ssh_helper = Path(remote.ssh_helper)
    command = ssh_command(remote)
    shell = shlex.split(command[-1])
    assert shell[:2] == ['bash', '-lc']
    lines = shell[2].splitlines()
    assert lines[0] == 'set -e'
    assert shlex.split(lines[2]) == ['cd', args.remote_project]
    child = shlex.split(lines[3])[1:]
    if mode:
        assert child[:2] == ['env', 'CURLING_STROKE_MODE=' + mode]
        child = child[2:]
    assert child[:5] == ['flock', '-n', '-E', '75', args.gpu_lock]
    child = child[5:]
    assert child[:3] == [args.remote_python, '-u', args.remote_project + '/scripts/stream_native.py']
    flags = dict(zip(child[3::2], child[4::2]))
    assert flags == {'--task': task, '--seed': '19', '--output': config['remote_output']}
    native = native_command(argparse.Namespace(task=task, seed=int(flags['--seed']), output=Path(flags['--output'])))
    assert native[native.index('--budget') + 1] == '100'
    # Run the real native launcher's CPU-only plan mode, with those exact values.
    result = subprocess.run([x for x in native if x not in ('--execute', '--headless')],
                            capture_output=True, text=True, check=True)
    plan = json.loads(result.stdout)
    assert plan['seed'] == 19 and plan['task'] == task
    assert not plan['native_physics_started'] and plan['public_task']['budget'] == 100
    assert 'seed' not in plan['public_task']
    if mode:
        assert plan['public_task']['curling_stroke_mode'] == mode


@pytest.mark.parametrize('task', NAMES)
def test_twelve_task_sensor_stream_has_no_seed_or_scene_truth(task, tmp_path):
    packet = PhysicsFixture('tower', 100).observe('ready')
    packet['calibration'] = calibration(task, 100)
    remote = tmp_path / 'native'; remote.mkdir()
    local = tmp_path / 'received'; local.mkdir()
    for index, camera in enumerate(packet['cameras']):
        path = remote / f'call_00000_{camera}.png'
        Image.new('RGB', (640, 480), (index*50, 70, 90)).save(path)
        packet['images'][camera] = str(path)
    envelope = pack(packet, task, remote)
    received = unpack(envelope, task, remote, local)
    assert {k:v for k,v in received.items() if k != 'images'} == {k:v for k,v in packet.items() if k != 'images'}
    for camera in packet['cameras']:
        assert Path(received['images'][camera]).read_bytes() == Path(packet['images'][camera]).read_bytes()
    for field in ('seed', 'future_sequence', 'friction', 'object_poses', 'score'):
        altered = deepcopy(envelope)
        altered['observation']['calibration']['task'][field] = 19
        with pytest.raises(ValueError):
            unpack(altered, task, remote, local)


@pytest.mark.parametrize('bad', [-1, True, 1.5, '1'])
def test_invalid_seed_rejected_before_any_client_or_robot(tmp_path, bad):
    import asyncio
    called = []
    with pytest.raises(ValueError):
        asyncio.run(run({'task': 'catch', 'seed': bad}, tmp_path/'policy',
                        robot_factory=lambda *a, **k: called.append(True)))
    assert not called and not (tmp_path/'policy').exists()


@pytest.mark.parametrize('output', ['/dev/shm/other/episode', '/dev/shm/agentbenchmark_eval_20261114/../old',
                                    '/dev/shm/agentbenchmark_eval_20261114', '/root/frozen project/runs/episode'])
def test_remote_path_cannot_escape_declared_new_root(output, tmp_path):
    args = launch_args(tmp_path)
    args.task, args.remote_output = 'catch', output
    with pytest.raises(ValueError):
        ssh_command(args)


def test_shell_paths_are_literal_not_interpolated(tmp_path):
    args = launch_args(tmp_path)
    args.task = 'catch'
    args.remote_project = '/root/project $(touch nope)'
    args.remote_output = args.remote_runs + '/catch_001'
    script = shlex.split(ssh_command(args)[-1])[2]
    assert shlex.split(script.splitlines()[2]) == ['cd', args.remote_project]
    assert shlex.split(script.splitlines()[3])[8] == args.remote_project + '/scripts/stream_native.py'


def test_gpu_lock_refusal_is_not_a_model_attempt(tmp_path, monkeypatch):
    import asyncio
    import hashlib
    import agentbenchmark.native_policy as policy
    binary = tmp_path/'client'
    binary.write_bytes(b'not launched')
    monkeypatch.setattr(policy, 'BINARY', binary)
    monkeypatch.setattr(policy, 'BINARY_SHA', hashlib.sha256(binary.read_bytes()).hexdigest())
    class LockedRobot:
        def __init__(self, *args, **kwargs): pass
        def receive(self): raise RuntimeError('No ready packet; lock was unavailable')
        def close(self): return {'returncode': 75, 'still_running': False}
    result = asyncio.run(policy.run({'task': 'catch', 'seed': 0, 'robot_command': ['synthetic']},
                                   tmp_path/'policy', robot_factory=LockedRobot))
    assert result['status'] == 'not_started' and result['stop_reason'] == 'gpu_lock_unavailable'
    assert result['robot_interactions'] == 0
    assert not (tmp_path/'policy/condition.json').exists()
    assert not (tmp_path/'policy/visual').exists()


@pytest.mark.parametrize('status,exit_code', [('submitted',0),('not_started',75)])
def test_single_episode_queue_records_exact_id_paths_and_exit(tmp_path, monkeypatch, status, exit_code):
    import scripts.run_terra_policy as launcher
    args = launch_args(tmp_path, seed=1)
    output = tmp_path/'pilot'
    argv = ['run_terra_policy.py','--episode-id','pilot_goalkeeper_r01','--tasks','goalkeeper',
            '--seed','1','--output',str(output)]
    for name in ('remote_project','remote_python','remote_activate','remote_runs','gpu_lock','ssh_helper','ssh_host','ssh_port'):
        argv += ['--'+name.replace('_','-'),str(getattr(args,name))]
    calls = []
    async def fake_run(config, policy_output):
        calls.append(config)
        sensors = Path(config['image_root']);sensors.mkdir()
        (sensors/'remote_exit.json').write_text(json.dumps({'exit':exit_code,'status':status}))
        return {'status':status,'pending_action':None,'robot_interactions':1 if exit_code==0 else 0}
    monkeypatch.setattr(launcher,'run',fake_run)
    monkeypatch.setattr(sys,'argv',argv)
    assert launcher.main() == (0 if exit_code==0 else 1)
    assert len(calls)==1 and calls[0]['seed']==1
    assert calls[0]['episode_id']=='pilot_goalkeeper_r01'
    assert calls[0]['remote_output']==args.remote_runs+'/pilot_goalkeeper_r01'
    record = json.loads((output/'runs/pilot_goalkeeper_r01/completion.json').read_text())
    assert record['result']['status']==status and record['remote_exit']['exit']==exit_code
    assert record['episode_id']=='pilot_goalkeeper_r01'
    coordinator = json.loads((output/'coordinator.json').read_text())
    assert coordinator['status']==('attempts_finished' if exit_code==0 else 'needs_inspection')
    assert len(coordinator['completed'])==1
    with pytest.raises(FileExistsError):launcher.main()
    assert len(calls)==1  # a repeated invocation cannot replay this episode


def test_queue_wait_wraps_actual_native_child(tmp_path):
    args=launch_args(tmp_path)
    args.gpu_wait_seconds=10800
    config=attempt_config(args,'tower',tmp_path/'tower_queue')
    assert config['gpu_wait_seconds']==10800
    assert config['robot_command'][-2:]==['--gpu-wait-seconds','10800']
    args.task='tower'
    args.remote_output=config['remote_output']
    command=shlex.split(ssh_command(args)[-1])[-1].splitlines()[-1]
    argv=shlex.split(command)
    assert argv[:9]==['exec','flock','-w','10800','-E','75',args.gpu_lock,args.remote_python,'-u']


def test_high_memory_lock_order_wraps_same_child(tmp_path):
    args=launch_args(tmp_path)
    args.task='grocery'
    args.remote_output=args.remote_runs+'/grocery_queue'
    args.gpu_wait_seconds=90
    args.extra_gpu_lock='/dev/shm/second_lane.lock'
    script=shlex.split(ssh_command(args)[-1])[-1].splitlines()[-1]
    argv=shlex.split(script)
    assert argv[1:13]==['flock','-w','90','-E','75',args.gpu_lock,
                         'flock','-w','90','-E','75',args.extra_gpu_lock]
    assert argv[13]==args.remote_python
    args.extra_gpu_lock=args.gpu_lock
    with pytest.raises(ValueError,match='distinct'):
        ssh_command(args)
