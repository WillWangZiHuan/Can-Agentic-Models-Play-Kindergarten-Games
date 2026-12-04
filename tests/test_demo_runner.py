"""Terminal evidence collection must finish and remain user-cancellable."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def start_demo(tmp_path, delay, partial_motion=False, curling_mode=None):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    shutil.copy2(Path(__file__).parents[1] / 'scripts/run_demo.py', scripts / 'run_demo.py')
    (scripts / 'run_native.py').write_text('''
import json,os,sys,time
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--output')+1]);out.mkdir()
(out/'child_pid').write_text(str(os.getpid()))
print(json.dumps({'state':{'status':'running'},'calibration':{'task':{'curling_stroke_mode':os.environ.get('CURLING_STROKE_MODE')}}}),flush=True)
if PARTIAL:
    request=json.loads(sys.stdin.readline());assert request['op']=='act'
    print(json.dumps({'state':{'status':'running'},'feedback':{'executed':True,'planning_status':'measured_speed_stop'}}),flush=True)
request=json.loads(sys.stdin.readline());assert request['op']=='submit'
print(json.dumps({'state':{'status':'submitted'}}),flush=True)
(out/'terminal_reply_sent').touch()
time.sleep(DELAY)
(out/'score.json').write_text(json.dumps({'score':1,'unit':'items','success':True}))
(out/'run_audit.json').write_text(json.dumps({'passed':True}))
'''.replace('DELAY', repr(delay)).replace('PARTIAL', repr(partial_motion)))
    config = tmp_path / 'demo.json'
    requests = [{'op': 'act'}, {'op': 'wait', 'physics_steps': 1}] if partial_motion else []
    config.write_text(json.dumps({'task': 'curling' if curling_mode else 'test', 'seed': 0, 'budget': 3,
                                 **({'curling_stroke_mode':curling_mode} if curling_mode else {}),
                                 'require_success': True, 'minimum_score': 1,
                                 'requests': requests + [{'op': 'submit', 'reason': 'done'}]}))
    output = tmp_path / 'episode'
    process = subprocess.Popen([sys.executable, str(scripts / 'run_demo.py'),
                                '--script', str(config), '--output', str(output)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 10
    while not (output / 'terminal_reply_sent').exists():
        if process.poll() is not None or time.monotonic() > deadline:
            process.kill()
            raise AssertionError(process.communicate())
        time.sleep(.01)
    return process, output


def test_demo_collects_evidence_after_terminal_reply(tmp_path):
    process, output = start_demo(tmp_path, .5)
    assert not output.with_suffix('.demo_result.json').exists()
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 0, (stdout, stderr)
    result = json.loads(output.with_suffix('.demo_result.json').read_text())
    assert result['passed'] and result['task_success'] and result['exit_code'] == 0


def test_demo_reports_motion_interrupted_after_it_started(tmp_path):
    process, output = start_demo(tmp_path, 0, partial_motion=True)
    process.communicate(timeout=10)
    result = json.loads(output.with_suffix('.demo_result.json').read_text())
    assert process.returncode == 1 and not result['passed'] and result['score'] == 1
    assert result['rejected_action']['feedback']['planning_status'] == 'measured_speed_stop'


def test_curling_demo_names_its_equipment_and_can_replay_on_the_paired_table(tmp_path,monkeypatch):
    for folder,override,expected in [('default',None,'hand_only'),('paired','hand','hand')]:
        case=tmp_path/folder
        case.mkdir()
        if override:
            monkeypatch.setenv('CURLING_STROKE_MODE',override)
        else:
            monkeypatch.delenv('CURLING_STROKE_MODE',raising=False)
        process,out=start_demo(case,0,curling_mode='hand_only')
        process.communicate(timeout=10)
        assert process.returncode==0
        assert json.loads(out.with_suffix('.demo_result.json').read_text())['curling_stroke_mode']==expected


def test_demo_cancellation_terminates_postprocessing_child(tmp_path):
    process, output = start_demo(tmp_path, 60)
    child = int((output / 'child_pid').read_text())
    process.send_signal(signal.SIGINT)
    process.communicate(timeout=10)
    assert process.returncode != 0
    result = json.loads(output.with_suffix('.demo_result.json').read_text())
    assert result['passed'] is False and 'error' in result
    try:
        os.kill(child, 0)
    except ProcessLookupError:
        pass
    else:
        raise AssertionError('Postprocessing child survived cancellation')
