"""Actual dynamic lifecycle + public observation contract with synthetic states."""
import json
from copy import deepcopy
import pytest
from test_session import PhysicsFixture
from agentbenchmark.dynamic_scenes import build,NAMES
from agentbenchmark.dynamic_session import DynamicSession
from agentbenchmark.dynamic_contacts import audit
from agentbenchmark.dynamic_motion import motor_poses
from agentbenchmark.evaluation import load_trace


class DynamicFixture(PhysicsFixture):
    def __init__(self,task,budget=3):
        super().__init__('tower',budget)
        self.task_scene=build(task)
        self.poses={b.name:[*b.position,*b.q] for b in self.task_scene.bodies}
        self.start_called=False
    def execute(self,request):
        if request['op']=='start':
            self.start_called=True;return {'executed':True}
        return super().execute(request)
    def audit_contacts(self,trace):
        return audit(self.task_scene,self.contacts,trace)


@pytest.mark.parametrize(('task','mode'),[(task,None) for task in NAMES if task != 'curling'] +
                         [('curling','pusher'),('curling','hand'),('curling','hand_only')])
def test_dynamic_wire_recording_and_terminal_score(task,mode,tmp_path,monkeypatch):
    if mode:
        monkeypatch.setenv('CURLING_STROKE_MODE',mode)
    backend=DynamicFixture(task)
    session=DynamicSession(backend,tmp_path,'synthetic_fixture',lambda packet:None)
    try:
        ready=session.start()
        rules=ready['calibration']['task']
        if task == 'curling':
            assert rules['protocol']==('curling-hand-v4' if mode=='hand_only' else 'curling-strokes-v3')
            assert rules['curling_stroke_mode']==backend.task_scene.parameters['stroke_mode']==mode
            from agentbenchmark.observation import validate
            other = 'pusher' if mode == 'hand' else 'hand'
            with monkeypatch.context() as audit_env:
                audit_env.setenv('CURLING_STROKE_MODE',other)
                validate(ready, task, 3, curling_mode=mode)
                with pytest.raises(ValueError):
                    validate(ready, task, 3, curling_mode=other)
        else:
            assert rules['protocol']=='tabletop-dynamic-development-v2'
        start_reply=session.request('{"op":"start"}')
        supports_start=task in ('catch','goalkeeper')
        assert backend.start_called is supports_start
        if not supports_start:
            assert start_reply['feedback']=={'executed':False,'error':'invalid_request'}
        session.request('{"op":"wait","physics_steps":1}')
        packet=session.request('{"op":"submit","reason":"fixture"}')
        assert session.completed
        assert packet['state']['status']==('budget_exhausted' if task=='push' else 'submitted')
        assert 'score' not in packet and 'object_poses' not in packet['state']
        trace=load_trace(tmp_path/'trace.json');trace.validate(backend.task_scene)
        score=json.loads((tmp_path/'score.json').read_text())
        assert score['native_task_accepted'] is False and score['score']==0
    finally:session.close()


def test_invalid_final_start_consumes_budget_and_finalizes(tmp_path):
    backend=DynamicFixture('catch',1)
    session=DynamicSession(backend,tmp_path,'synthetic_fixture',lambda packet:None)
    try:
        session.start()
        result=session.request('{"op":"start","object_pose":[0,0,0]}')
        assert not backend.start_called
        assert result['feedback']=={'executed':False,'error':'invalid_request'}
        assert backend.episode.status=='budget_exhausted' and session.completed
    finally:session.close()


def test_partial_execution_failure_retains_pending_request(tmp_path):
    backend=DynamicFixture('push',3);backend.fail_after_step=True
    session=DynamicSession(backend,tmp_path,'synthetic_fixture',lambda packet:None)
    try:
        session.start()
        with pytest.raises(RuntimeError):session.request('{"op":"wait","physics_steps":1}')
        assert (tmp_path/'pending_request.json').is_file()
        assert not (tmp_path/'score.json').exists()
        assert backend.episode.status=='interrupted'
    finally:session.close()


def test_push_early_submission_cannot_end_scoring_episode(tmp_path):
    backend=DynamicFixture('push',3)
    session=DynamicSession(backend,tmp_path,'synthetic_fixture',lambda packet:None)
    try:
        session.start()
        packet=session.request('{"op":"submit","reason":"inside now"}')
        assert packet['feedback']=={'executed':False,'error':'invalid_request'}
        assert backend.episode.status=='running' and not session.completed
        assert not (tmp_path/'score.json').exists()
        session.request('{"op":"wait","physics_steps":1}')
        session.request('{"op":"wait","physics_steps":1}')
        assert session.completed and backend.episode.status=='budget_exhausted'
    finally:session.close()
