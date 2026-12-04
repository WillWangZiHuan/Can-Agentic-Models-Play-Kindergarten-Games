"""Offline audit rejects incomplete machine clocks and false grasp evidence."""
import gzip
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from agentbenchmark.dynamic_contacts import audit_run
from agentbenchmark.dynamic_motion import target_position
from agentbenchmark.dynamic_scenes import build
from test_dynamic_evaluation import fixture, pusher_grip_events


def artifacts(tmp_path, scene, trace, pairs=()):
    contacts=tmp_path/'contacts.jsonl.gz';clock=tmp_path/'apparatus_clock.json'
    with gzip.open(contacts,'wt') as stream:
        for tick in range(len(trace.frames)):
            stream.write(json.dumps({'tick':tick,'monitor_ready':True,'pairs':pairs})+'\n')
    clock.write_text(json.dumps({'dt':trace.dt,'mode':'development_simulation_time_requests_pause',
        'start_physics_tick':0,'motor_tick':len(trace.frames)-1}))
    return contacts,clock


def test_motor_clock_and_recorded_motion_must_agree(tmp_path):
    scene=build('train');trace=fixture(scene);contacts,clock=artifacts(tmp_path,scene,trace)
    assert audit_run(scene,trace,contacts,clock)['coverage_complete']
    trace.frames[10].poses['wagon_load'][0]+=.01
    with pytest.raises(ValueError,match='Motor target'):
        audit_run(scene,trace,contacts,clock)


@pytest.mark.parametrize('field,value', [('motor_tick',49),('start_physics_tick',21),('dt',.004)])
def test_clock_tampering_cannot_produce_a_valid_score(tmp_path,field,value):
    scene=build('train');trace=fixture(scene);contacts,clock=artifacts(tmp_path,scene,trace)
    data=json.loads(clock.read_text());data[field]=value;clock.write_text(json.dumps(data))
    with pytest.raises(ValueError):audit_run(scene,trace,contacts,clock)


@pytest.mark.parametrize('same_arm', [True,False])
def test_start_needs_opposing_fingers_on_one_hand(tmp_path,same_arm):
    scene=build('catch');trace=fixture(scene)
    for frame in trace.frames:frame.poses['cup'][2]+=.1
    pairs=[['cup','robot:/World/robot0/link7'],
           ['cup',f'robot:/World/robot{0 if same_arm else 1}/link8']]
    contacts,clock=artifacts(tmp_path,scene,trace,pairs)
    result=audit_run(scene,trace,contacts,clock)
    assert ('tool_not_held_before_start' in result['missing_success_evidence']) is not same_arm


@pytest.mark.parametrize('task',['train','push'])
def test_automatic_apparatus_cannot_be_switched_off(tmp_path,task):
    scene=build(task);trace=fixture(scene)
    contacts,clock=artifacts(tmp_path,scene,trace)
    clock_data=json.loads(clock.read_text())
    clock_data.update(start_physics_tick=None,motor_tick=0)
    clock.write_text(json.dumps(clock_data))
    with pytest.raises(ValueError,match='tick zero'):audit_run(scene,trace,contacts,clock)


def test_native_cli_replays_contacts_by_default(tmp_path):
    scene=build('push')
    def follow_box(t,poses):
        poses['slider']=[*target_position(scene,t),.017,1,0,0,0]
    trace=fixture(scene,follow_box)
    scene_path=tmp_path/'scene.json'
    trace_path=tmp_path/'trace.json'
    out=tmp_path/'score.json'
    scene_path.write_text(json.dumps(scene.to_dict()))
    trace_path.write_text(json.dumps({**asdict(trace),'schema':'tabletop-trace-v1','source':'native_capture'}))
    command=[sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/evaluate_trace.py'),
             '--scene',str(scene_path),'--trace',str(trace_path),'--output',str(out)]
    missing=subprocess.run(command,capture_output=True,text=True)
    assert missing.returncode==2 and 'require --contacts' in missing.stderr
    assert not out.exists()
    artifacts(tmp_path,scene,trace,[['slider','robot:/World/robot0/link7']])
    subprocess.run(command,check=True,capture_output=True)
    result=json.loads(out.read_text())
    assert result['state_only_score']>0 and result['score']==0
    assert result['contact_audit']['violations'][0]['rule']=='direct_hand_contact'


def test_train_holds_on_contact_then_resumes_without_jumping(tmp_path):
    from agentbenchmark.dynamic_motion import motor_poses
    scene = build('train')
    trace = fixture(scene)
    contacts, clock = artifacts(tmp_path, scene, trace)
    held = {10, 11, 12}
    motor_tick = 0
    with gzip.open(contacts, 'wt') as stream:
        for tick, frame in enumerate(trace.frames):
            if tick and tick - 1 not in held:
                motor_tick += 1
            frame.poses.update(motor_poses(scene, motor_tick * trace.dt))
            pairs = [['wagon_load', 'robot:/World/robot0/link8']] if tick in held else []
            stream.write(json.dumps({'tick': tick, 'monitor_ready': True, 'pairs': pairs}) + '\n')
    data = json.loads(clock.read_text())
    data['motor_tick'] = motor_tick
    clock.write_text(json.dumps(data))
    result = audit_run(scene, trace, contacts, clock)
    assert result['violations'] == [{'tick': 10, 'target': 'wagon_load', 'rule': 'interfered_with_train'}]
    trace.frames[12].poses['wagon_load'] = motor_poses(scene, 12 * trace.dt)['wagon_load']
    with pytest.raises(ValueError, match='Motor target'):
        audit_run(scene, trace, contacts, clock)


@pytest.mark.parametrize(('push_time','expected_seconds'),[(1.,1.),(2.,0.),(2.1,0.)])
def test_push_only_earns_time_after_its_own_decision_phase_contact(push_time,expected_seconds):
    from agentbenchmark.dynamic_contacts import audit
    from agentbenchmark.evaluation import evaluate
    scene=build('push')
    def centered(t,poses):
        poses['slider']=[*target_position(scene,t),.017,1,0,0,0]
    trace=fixture(scene,centered)
    pairs=[['pusher','slider'],['pusher','robot:/World/robot0/link7'],['pusher','robot:/World/robot0/link8']]
    tick=round(push_time/trace.dt)
    rows=[dict(tick=i,monitor_ready=True,pairs=pairs if i==tick else []) for i in range(len(trace.frames))]
    rows[tick]['events']=pusher_grip_events()
    contacts=audit(scene,rows,trace)
    result=evaluate(scene,trace,contacts)
    assert result['inside_seconds']==pytest.approx(2.)
    assert result['score']==pytest.approx(expected_seconds)
    assert ('no_pusher_slider_contact' in contacts['missing_success_evidence']) == (push_time>trace.decision_end)
    rows[tick]['events'][1]['points'][0]['normal_world']=[1.,0.,0.]
    assert 'tool_not_held_during_interaction' in {v['rule'] for v in audit(scene,rows,trace)['violations']}
