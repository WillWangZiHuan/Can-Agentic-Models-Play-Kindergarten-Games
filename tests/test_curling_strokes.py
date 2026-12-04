"""Positive and negative controls for scoring curling with either actuator."""
import pytest

from agentbenchmark.curling_rules import inspect_hand_stroke
from agentbenchmark.dynamic_contacts import audit
from agentbenchmark.dynamic_protocol import public_task
from agentbenchmark.dynamic_scenes import build
from agentbenchmark.evaluation import evaluate
from test_dynamic_evaluation import fixture, pusher_grip_events


def test_stroke_modes_share_geometry_and_validate_public_rules(monkeypatch):
    monkeypatch.delenv('CURLING_STROKE_MODE',raising=False)
    assert build('curling').parameters['stroke_mode']==public_task('curling',100)['curling_stroke_mode']=='hand_only'
    monkeypatch.setenv('CURLING_STROKE_MODE', 'pusher')
    rod = build('curling', 3)
    monkeypatch.setenv('CURLING_STROKE_MODE', 'hand')
    hand = build('curling', 3)
    assert rod.bodies == hand.bodies
    assert {k:v for k,v in rod.parameters.items() if k!='stroke_mode'} == {
        k:v for k,v in hand.parameters.items() if k!='stroke_mode'}
    assert hand.parameters['stroke_mode'] == public_task('curling', 100)['curling_stroke_mode'] == 'hand'
    monkeypatch.setenv('CURLING_STROKE_MODE','hand_only')
    clear=build('curling',3)
    assert clear.bodies==[body for body in hand.bodies if body.name not in ('pusher','pusher_rest')]
    assert clear.parameters['version']==public_task('curling',100)['protocol']=='curling-hand-v4'
    monkeypatch.setenv('CURLING_STROKE_MODE', 'invalid')
    with pytest.raises(ValueError):
        build('curling')


@pytest.mark.parametrize('mode', ['pusher','hand','hand_only'])
def test_curling_stage_matches_the_equipment_for_each_mode(tmp_path,mode):
    from pxr import Usd
    from agentbenchmark.dynamic_assets import write_dynamic_scene
    from agentbenchmark.dynamic_scenes import curling
    path=tmp_path/'rink.usda'
    write_dynamic_scene(curling(mode=mode),path)
    stage=Usd.Stage.Open(str(path))
    for name in ('pusher','pusher_rest'):
        assert bool(stage.GetPrimAtPath('/World/'+name))==(mode != 'hand_only')
    assert stage.GetPrimAtPath('/World/markings/ring_2')


@pytest.mark.parametrize('mode', ['pusher','hand','hand_only'])
def test_native_score_requires_a_personal_stroke_per_puck(monkeypatch, mode):
    monkeypatch.setenv('CURLING_STROKE_MODE', mode)
    scene = build('curling')
    def positions(t, poses):
        if t >= 1:
            for i,puck in enumerate(scene.parameters['pucks']):
                poses[puck] = [(i-1)*.07, .21, .017, 1,0,0,0]
    trace = fixture(scene,positions)
    rows = [dict(tick=i,pairs=[],monitor_ready=True) for i in range(len(trace.frames))]
    actor = 'pusher' if mode=='pusher' else 'robot:/World/robot0/link7'
    grip = [['pusher','robot:/World/robot0/link7'],['pusher','robot:/World/robot0/link8']] if mode=='pusher' else []
    for tick,puck in [(1,'puck_00'),(3,'puck_01')]:
        rows[tick]['pairs'] = [[actor,puck],*grip]
        if grip:
            rows[tick]['events'] = pusher_grip_events()
    partial = evaluate(scene,trace,audit(scene,rows,trace))
    assert [d['ring_points'] for d in partial['pucks']] == [1,3,1]
    assert [d['score'] for d in partial['pucks']] == [1,3,0]
    assert partial['score']==4 and not partial['success']
    rows[5]['pairs'] = [[actor,'puck_02'],*grip]
    if grip:
        rows[5]['events'] = pusher_grip_events()
    complete = evaluate(scene,trace,audit(scene,rows,trace))
    assert complete['score']==5 and complete['success']
    rows[10]['pairs']=[['robot:/World/robot0/link2','puck_01']]
    invalid = evaluate(scene,trace,audit(scene,rows,trace))
    assert invalid['score']==sum(puck['score'] for puck in invalid['pucks'])==sum(
        puck['score'] for puck in complete['pucks'] if puck['puck']!='puck_01')
    assert invalid['eligible_pucks']==['puck_00','puck_02']
    assert not invalid['success']
    assert invalid['state_only_score']==5


def test_hand_push_accepts_neighbouring_fingers_but_rejects_clamping_and_carrying(monkeypatch):
    monkeypatch.setenv('CURLING_STROKE_MODE','hand')
    scene=build('curling')
    trace=fixture(scene)
    puck='puck_00'
    def touch(link,normal,reverse=False):
        pair=['robot:/World/robot0/'+link,puck]
        return dict(actual_contact=True,actors=pair[::-1] if reverse else pair,
                    points=[dict(separation_m=0,impulse_Ns=[0,1,0],normal_world=normal)])
    a = touch('link7',[0,1,0])
    same_side = touch('link8',[0,-1,0],reverse=True)
    opposite = touch('link8',[0,1,0],reverse=True)
    assert inspect_hand_stroke(scene,trace.frames[0],puck,{'events':[a,same_side]}) is None
    assert inspect_hand_stroke(scene,trace.frames[0],puck,{'events':[a,opposite]})=='puck_pinched_by_hand'
    trace.frames[0].poses[puck][2]+=.02
    assert inspect_hand_stroke(scene,trace.frames[0],puck,{'events':[a]})=='puck_lifted_by_hand'


def test_hand_condition_rejects_tool_arm_late_contact_and_recontact(monkeypatch):
    monkeypatch.setenv('CURLING_STROKE_MODE','hand')
    scene=build('curling'); trace=fixture(scene)
    rows=[dict(tick=i,pairs=[],monitor_ready=True) for i in range(len(trace.frames))]
    rows[1]['pairs']=[['pusher','puck_00']]
    rows[2]['pairs']=[['robot:/World/robot0/link2','puck_01']]
    for i in (3,7):
        rows[i]['pairs']=[['robot:/World/robot0/link7','puck_02']]
    trace.frames[7].poses['puck_02'][1]=0.
    rules={v['rule'] for v in audit(scene,rows,trace)['violations']}
    assert {'pusher_used_in_hand_trial','direct_hand_contact','puck_recontact_after_release',
            'hand_contact_beyond_release_line'}<=rules


def test_recontact_keeps_other_releases_and_forward_credit():
    from agentbenchmark.curling_rules import eligible_pucks, PER_PUCK_VERSION
    from agentbenchmark.experiment_scoring import progress_card
    from agentbenchmark.normalized_scoring import score_100
    from agentbenchmark.process_credit import milestone
    scene=build('curling')
    def positions(t, poses):
        if t>=1:
            for i,puck in enumerate(scene.parameters['pucks']):
                poses[puck]=[(i-1)*.07,.21,.017,1,0,0,0]
    trace=fixture(scene,positions)
    names=scene.parameters['pucks']
    contacts=dict(coverage_complete=True,missing_success_evidence=[],
                  violations=[dict(rule='puck_recontact_after_release',target=names[0],tick=5)],
                  puck_strokes=dict(zip(names,(2,1,1))))
    outcome=evaluate(scene,trace,contacts)
    assert eligible_pucks(outcome['pucks'],contacts)==set(names[1:])
    card=progress_card(scene,outcome,contacts)
    assert card['components']['points_by_puck']==[0]+[p['ring_points'] for p in outcome['pucks'][1:]]
    assert sum(card['components']['points_by_puck'])==outcome['score']
    assert milestone(scene,names[1],None,trace.frames[-1],False,outcome,contacts)=='released_forward_stroke'
    card['process_credit']={'points':2}
    normalized=score_100(scene,trace,outcome,contacts,card,version=PER_PUCK_VERSION)
    points={s['name']:s['points'] for s in normalized['stages']}
    for field,stage in [('release_credit','legal_releases'),('approach_credit','approach_to_outer_ring'),('ring_credit','legal_ring_points')]:
        assert normalized['per_puck'][0][field]==0
        assert sum(p[field] for p in normalized['per_puck'])==pytest.approx(points[stage])
    assert points['legal_releases']==10 and points['early_operation']==6
    assert points['approach_to_outer_ring']>0
    assert points['legal_ring_points']==pytest.approx(50*outcome['score']/9)
    contacts['violations']=[dict(rule='tool_not_held_during_interaction',target='pusher')]
    contacts['unheld_tool_pucks']=[names[1]]
    assert eligible_pucks(outcome['pucks'],contacts)=={names[2]}
    contacts['missing_success_evidence']=['missing_contact_stream']
    assert not eligible_pucks(outcome['pucks'],contacts)


def test_push_distance_uses_final_xy_even_on_recontact_or_simultaneous_push():
    from agentbenchmark.curling_rules import PUSH_DISTANCE_VERSION
    from agentbenchmark.normalized_scoring import score_100
    scene = build('curling')
    trace = fixture(scene)
    names = scene.parameters['pucks']
    goal = scene.parameters['target_center_xy_m']
    rows = [dict(tick=i, monitor_ready=True, pairs=[]) for i in range(len(trace.frames))]
    hand = 'robot:/World/robot0/link7'
    rows[1]['pairs'] = [[hand, names[0]], [names[1], 'pusher']]
    rows[-1]['pairs'] = [[names[0], hand]]
    for i, frame in enumerate(trace.frames[1:], 1):
        for name in names:
            frame.poses[name][:2] = goal
        if i == len(rows)-1:
            start = trace.frames[0].poses[names[1]]
            frame.poses[names[1]][:2] = [(x+y)/2 for x,y in zip(start, goal)]
    score = score_100(scene, trace, {}, {}, {}, rows=iter(rows))
    assert score['version'] == PUSH_DISTANCE_VERSION
    assert [p['push_credit'] for p in score['per_puck']] == [5,5,0]
    assert [p['approach_fraction'] for p in score['per_puck']] == pytest.approx([1,.5,0])
    assert score['total'] == 52.50
    rows[1]['pairs'].append([hand, names[2]])
    trace.frames[-1].poses[names[1]][:2] = goal
    assert score_100(scene, trace, {}, {}, {}, rows=rows)['total'] == 100


@pytest.mark.parametrize('displacement,base', [(0.,0),(.00199,0),(.002,0),(.00201,5)])
def test_push_requires_strict_horizontal_displacement_and_clips_regression(displacement,base):
    from agentbenchmark.curling_rules import push_distance_score
    scene = build('curling')
    trace = fixture(scene)
    name = scene.parameters['pucks'][0]
    rows = [dict(tick=i, monitor_ready=True, pairs=[]) for i in range(len(trace.frames))]
    rows[1]['pairs'] = [[name,'robot:/World/robot0/link3']]
    for frame in trace.frames[1:]:
        frame.poses[name][1] -= displacement
        frame.poses[name][2] += .1
    assert push_distance_score(scene,trace,rows)['total'] == base


def test_push_can_finish_gliding_after_release_but_a_later_bump_is_independent():
    from agentbenchmark.curling_rules import push_distance_score
    scene = build('curling')
    trace = fixture(scene)
    a,b,c = scene.parameters['pucks']
    rows = [dict(tick=i, monitor_ready=True, pairs=[]) for i in range(len(trace.frames))]
    rows[1]['pairs'] = [[p,'robot:/World/robot0/link8'] for p in (a,b,c)]
    rows[3]['pairs'] = [[b,a]]
    # a glides directly after the last touch; b is later moved by the collision;
    # c stays still after contact, then moves independently much later.
    for i,frame in enumerate(trace.frames[1:],1):
        frame.poses[a][1] -= .001 if i==1 else .004
        frame.poses[b][1] -= min(i, 2)*.0007 if i < 3 else .004
        frame.poses[c][1] -= .004 if i>5 else 0.
    score = push_distance_score(scene,trace,rows)
    assert [p['push_tick'] for p in score['per_puck']] == [2,None,None]
    assert score['total'] == 5
    with pytest.raises(ValueError):
        push_distance_score(scene,trace,rows[:-1])


@pytest.mark.parametrize('mode', ['hand_only','hand','pusher'])
def test_new_observation_rules_and_explicit_frozen_prompt(mode):
    from agentbenchmark.curling_rules import COMMON_RULES, RULES, PER_PUCK_VERSION, PUSH_DISTANCE_VERSION
    from agentbenchmark.observation import calibration
    new = calibration('curling',100,curling_mode=mode)['task']
    assert new == public_task('curling',100,curling_mode=mode)
    assert new['score_version'] == PUSH_DISTANCE_VERSION
    assert all(part in new['rules'] for part in ('5 points','85/3','final frame','more than 2 mm','Repeated contact and simultaneous pushes are allowed'))
    old = calibration('curling',100,curling_mode=mode,curling_score_version=PER_PUCK_VERSION)['task']
    assert 'score_version' not in old and old['rules'] == RULES[mode]+COMMON_RULES
