"""Counterexamples for scoring: geometry success cannot bypass task constraints."""
from copy import deepcopy
import numpy as np
import pytest
from agentbenchmark.dynamic_scenes import build
from agentbenchmark.dynamic_evaluation import evaluate,sphere_in_cup
from agentbenchmark.dynamic_motion import motor_poses,target_position
from agentbenchmark.evaluation import Frame,Trace


def fixture(scene,change=lambda t,p:None,dt=.1):
    frames=[]
    for tick in range(round(5/dt)+1):
        t=tick*dt;poses={b.name:[*b.position,*b.q] for b in scene.bodies}
        poses.update(motor_poses(scene,t))
        change(t,poses)
        frames.append(Frame(t,poses,[[[2,2,2],[3,3,3]]]))
    return Trace(frames,2.,dt,'synthetic_fixture')


def pusher_grip_events():
    return [dict(actual_contact=True,actors=['pusher','robot:/World/robot0/'+link],
                 points=[dict(normal_world=[sign,0.,0.],impulse_Ns=[.001*sign,0.,0.],separation_m=0.)])
            for link,sign in [('link7',1.),('link8',-1.)]]


def test_initial_states_cannot_score_without_operation():
    for task in ['catch','train','goalkeeper','curling','carry','push']:
        scene=build(task)
        result=evaluate(scene,fixture(scene))
        assert result['score']==0,task
        assert result['native_task_accepted'] is False


def test_cup_containment_respects_tilt_and_ball_radius():
    scene=build('catch');f=fixture(scene).frames[0]
    f.poses['cup']=[0,0,.2,1,0,0,0]
    f.poses['ball_00']=[.04,0,.24,1,0,0,0]
    assert not sphere_in_cup(f,'ball_00','cup',.014,.045,.006,.076)
    f.poses['ball_00']=[0,0,.24,1,0,0,0]
    assert sphere_in_cup(f,'ball_00','cup',.014,.045,.006,.076)
    f.poses['cup']=[0,0,.2,0,1,0,0]
    assert not sphere_in_cup(f,'ball_00','cup',.014,.045,.006,.076)


def test_one_dropped_green_does_not_erase_legal_catches():
    from agentbenchmark.evaluation import evaluate as score_episode
    scene = build('catch')
    green = scene.parameters['green']
    red = sorted(set(scene.parameters['balls']) - set(green))

    def catch_balls(t, poses):
        poses['cup'] = [0, -.25, .2, 1, 0, 0, 0]
        for i, ball in enumerate(green):
            poses[ball] = [.016 * (1 if i % 2 else -1), -.25 + .016 * (1 if i // 2 else -1),
                           .235, 1, 0, 0, 0]
        if t < 1.:
            poses[green[0]][2] = .014
            poses[red[0]] = [0, -.25, .235, 1, 0, 0, 0]

    trace = fixture(scene, catch_balls)
    contacts = dict(coverage_complete=True, red_recovered=red,
                    violations=[dict(tick=1, rule='green_ball_dropped', target=green[0])])
    result = score_episode(scene, trace, contacts)
    assert result['score'] == 2  # Three eligible green catches minus one red.
    assert result['success'] is False
    contacts['violations'].append(dict(tick=2, rule='direct_hand_contact', target=green[1]))
    assert score_episode(scene, trace, contacts)['score'] == 0


def test_train_requires_all_six_distinct_correct_transfers():
    from agentbenchmark.geometry import rotation,corners
    scene=build('train')
    def transfer(t,p):
        for group,destination in [('load_cargo','wagon_load'),('unload_cargo','unload_station')]:
            for i,name in enumerate(scene.parameters[group]):
                body=scene.mapping()[name]
                lower=corners(body,[0,0,0,1,0,0,0])[:,2].min()
                offset=rotation(p[destination][3:])@np.array([(i-1)*.064,0,.007-lower])
                p[name]=list(np.array(p[destination][:3])+offset)+list(p[destination][3:])
    trace=fixture(scene,transfer)
    assert evaluate(scene,trace)['score']==6
    for f in trace.frames:f.poses['load_cargo_00'][0]+=.3
    assert evaluate(scene,trace)['score']==5
    # Being in the right tray while still held cannot count as a completed transfer.
    for f in trace.frames:f.robot_boxes=[[[.04,-.49,.005],[.30,-.35,.10]]]
    assert evaluate(scene,trace)['score']==2


def test_push_scores_duration_and_whole_object_not_one_time_completion():
    scene=build('push')
    def centered(t,p):p['slider']=[*target_position(scene,t),.017,1,0,0,0]
    result=evaluate(scene,fixture(scene,centered))
    assert result['score']==pytest.approx(2.)
    assert result['unit']=='inside_seconds' and result['inside_fraction']==pytest.approx(1.)
    assert result['success'] is None  # Continuous tracking has no one-off completion.
    def edge(t,p):
        centered(t,p);p['slider'][0]+=.05
    assert evaluate(scene,fixture(scene,edge))['score']==0
    def intermittent(t,p):
        centered(t,p)
        if .8<=t<1.2:p['slider'][0]+=.2
    interrupted=evaluate(scene,fixture(scene,intermittent))
    assert interrupted['score']==pytest.approx(1.5)
    assert interrupted['longest_inside_seconds']==pytest.approx(.8)
    assert interrupted['score']<result['score']


def test_push_does_not_credit_final_observation_or_bridge_an_exit():
    scene=build('push')
    def late(t,p):
        if t>=2.:p['slider']=[*target_position(scene,t),.017,1,0,0,0]
    assert evaluate(scene,fixture(scene,late))['score']==0
    def transient(t,p):
        if t<.6:p['slider']=[*target_position(scene,t),.017,1,0,0,0]
    result=evaluate(scene,fixture(scene,transient))
    assert result['score']==pytest.approx(.5)
    assert result['inside_fraction']==pytest.approx(.25)


def test_goal_crossing_cannot_be_undone_by_later_recovery():
    scene=build('goalkeeper')
    def bounced(t,p):p['ball_00']=[0,-.36 if t<1 else .1,.023,1,0,0,0]
    result=evaluate(scene,fixture(scene,bounced))
    assert result['goal_times'] and result['score']==0


def test_goalkeeper_return_is_not_undone_by_later_far_end_exit():
    scene=build('goalkeeper')
    def returned(t,p):
        p['ball_00']=[0,-.25 if t<1 else .1,.022,1,0,0,0]
        if t>=3:p['ball_00']=[0,.6,-.2,1,0,0,0]
    assert evaluate(scene,fixture(scene,returned))['success']
    def under_table(t,p):
        p['ball_00']=[0,-.4 if t<1 else .1,-.2,1,0,0,0]
    result=evaluate(scene,fixture(scene,under_table))
    assert not result['success'] and not result['goal_times']


def test_curling_puck_floating_over_target_is_not_scored():
    scene=build('curling')
    def landed(t,p):p['puck_00']=[*scene.parameters['target_center_xy_m'],.017,1,0,0,0]
    assert evaluate(scene,fixture(scene,landed))['score']==3
    def floating(t,p):landed(t,p);p['puck_00'][2]=.2
    assert evaluate(scene,fixture(scene,floating))['score']==0


def test_carry_rejects_throwing_over_obstacles_without_table_bounce():
    scene=build('carry')
    def thrown(t,p):
        if .4<t<1.:p['ball_00']=[0,-.2,.1,1,0,0,0]
        if t>=1.:p['ball_00']=[*scene.parameters['finish_center_xy_m'],.019,1,0,0,0]
    result=evaluate(scene,fixture(scene,thrown))
    assert not result['goal_retained'] and result['left_spoon'] and result['score']==0


def test_contact_recontact_and_hand_bypass_are_detected(monkeypatch):
    from agentbenchmark.dynamic_contacts import audit
    monkeypatch.setenv('CURLING_STROKE_MODE','pusher')
    scene=build('curling')
    trace=fixture(scene)
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    grip=[['pusher','robot:/World/robot0/link7'],['pusher','robot:/World/robot0/link8']]
    rows[1]['pairs']=[['pusher','puck_00'],*grip]
    rows[2]['pairs']=[['pusher','puck_00'],*grip]
    rows[15]['pairs']=[['pusher','puck_00'],*grip]
    for i in (1,2,15):
        rows[i]['events']=pusher_grip_events()
    rows[16]['pairs']=[['robot:finger','puck_01']]
    result=audit(scene,rows,trace)
    assert {x['rule'] for x in result['violations']}=={'puck_recontact_after_release','direct_hand_contact'}
    with pytest.raises(ValueError):audit(scene,rows[:-1],trace)


def test_static_fixture_names_are_normalized_for_illegal_contacts():
    from agentbenchmark.dynamic_contacts import audit
    scene=build('carry');trace=fixture(scene)
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    rows[10]['pairs']=[['ball_00','fixture:/World/envs/env_0/Table/material/mesh']]
    rows[11]['pairs']=[['spoon','fixture:/World/Tabletop/obstacle_l/shape_0']]
    result=audit(scene,rows,trace)
    assert {v['rule'] for v in result['violations']}=={'ball_touched_other_surface','spoon_braced_on_obstacle'}


def test_green_dropped_then_recovered_is_still_illegal():
    from agentbenchmark.dynamic_contacts import audit
    scene=build('catch');trace=fixture(scene);green=scene.parameters['green'][0]
    red=next(n for n in scene.parameters['balls'] if n not in scene.parameters['green'])
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    rows[10]['pairs']=[[green,'fixture:/World/Tabletop/reject_bin/shape_0'],[red,'fixture:/World/Tabletop/reject_bin/shape_0']]
    assert audit(scene,rows,trace)['violations']==[{'tick':10,'rule':'green_ball_dropped','target':green}]


def test_lifted_slider_cannot_score_after_being_put_back():
    scene=build('push')
    def lifted(t,p):p['slider']=[*target_position(scene,t),.08 if t==.1 else .017,1,0,0,0]
    result=evaluate(scene,fixture(scene,lifted))
    assert result['inside_seconds'] > 0
    assert result['lifted'] and result['score']==0 and not result['success']


def test_parked_paddle_cannot_substitute_for_a_held_tool():
    from agentbenchmark.dynamic_contacts import audit
    scene=build('goalkeeper');trace=fixture(scene)
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    rows[10]['pairs']=[['paddle','ball_00']]
    assert any(v['rule']=='tool_not_held_during_interaction' for v in audit(scene,rows,trace)['violations'])


@pytest.mark.parametrize('dt',[.1,.004])
def test_returned_ball_does_not_allow_prolonged_paddle_trapping(dt):
    from agentbenchmark.dynamic_contacts import audit
    scene=build('goalkeeper')
    def returned(t,p):p['ball_00']=[0,-.25 if t<1 else .1,.022,1,0,0,0]
    trace=fixture(scene,returned,dt)
    assert evaluate(scene,trace)['success']
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    held=[['paddle','ball_00'],['paddle','robot:/World/robot0/link7'],
          ['paddle','robot:/World/robot0/link8']]
    # Exactly the declared limit is allowed; one more observed interval is not.
    end=4+round(.3/dt)
    for i in range(4,end):rows[i]['pairs']=held
    assert not audit(scene,rows,trace)['violations']
    rows[end]['pairs']=held
    assert [v['rule'] for v in audit(scene,rows,trace)['violations']]==['ball_trapped_by_paddle']


def test_goal_frame_contact_limit_is_continuous_and_applies_to_hand_or_paddle():
    from agentbenchmark.dynamic_contacts import audit
    scene=build('goalkeeper')
    trace=fixture(scene,dt=.004)
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    for i in range(1,76):
        rows[i]['pairs']=[['robot:/World/robot0/link8','fixture:/World/Tabletop/crossbar/shape_0']]
    rows[77]['pairs']=[['paddle','goalpost_0']]
    assert not audit(scene,rows,trace)['violations']
    rows[76]['pairs']=[['paddle','goal_net']]
    assert audit(scene,rows,trace)['violations']==[
        {'tick':76,'rule':'sustained_goal_frame_contact','target':'goal_frame'}]


def test_target_hold_does_not_allow_top_pressing_the_slider():
    from agentbenchmark.dynamic_contacts import audit
    scene=build('push')
    def centered(t,p):p['slider']=[*target_position(scene,t),.017,1,0,0,0]
    trace=fixture(scene,centered)
    assert evaluate(scene,trace)['score'] > 0
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    rows[10]['pairs']=[['pusher','slider'],['pusher','robot:/World/robot0/link7'],
                       ['pusher','robot:/World/robot0/link8']]
    event={'actual_contact':True,'actors':['slider','pusher'],
           'points':[{'normal_world':[1.,0.,0.]}]}
    rows[10]['events']=[event,*pusher_grip_events()]
    assert not audit(scene,rows,trace)['violations']
    event['points'][0]['normal_world']=[0.,0.,-1.]
    assert [v['rule'] for v in audit(scene,rows,trace)['violations']]==['pressed_slider_from_above']
    event['actual_contact']=False
    assert not audit(scene,rows,trace)['violations']


def test_retained_ball_at_goal_cannot_erase_earlier_overheight():
    scene=build('carry')
    def carried(t,p):
        if t>=1.:
            p['spoon']=[.14,-.28,.06,1,0,0,0]
            p['ball_00']=[.14,-.28,.078,1,0,0,0]
        elif .4<t<.8:
            p['spoon'][2]+=.2;p['ball_00'][2]+=.2
    result=evaluate(scene,fixture(scene,carried))
    assert result['goal_retained'] and result['overheight']
    assert not result['dropped'] and not result['left_spoon']
    assert result['score']==0 and not result['success']


def test_carry_arrival_keeps_ball_in_spoon_and_rejects_pouring():
    scene=build('carry')
    def arrived(t,p):
        if t>=1.:
            p['spoon']=[.14,-.28,.06,1,0,0,0]
            p['ball_00']=[.14,-.28,.078,1,0,0,0]
    result=evaluate(scene,fixture(scene,arrived))
    assert result['success'] and result['goal_retained']
    def poured(t,p):
        arrived(t,p)
        if t>=1.5:p['ball_00']=[.14,-.28,.018,1,0,0,0]
    result=evaluate(scene,fixture(scene,poured))
    assert not result['success'] and result['left_spoon']
    def dropped_then_recovered(t,p):
        arrived(t,p)
        if .5<t<1.:p['ball_00']=[-.29,-.28,.012,1,0,0,0]
    result=evaluate(scene,fixture(scene,dropped_then_recovered))
    assert result['goal_retained'] and result['dropped'] and not result['success']


def test_carry_goal_requires_current_opposed_grip_and_no_ball_goal_contact():
    from agentbenchmark.dynamic_contacts import audit
    scene=build('carry');trace=fixture(scene)
    rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
    assert 'spoon_not_held_at_goal' in audit(scene,rows,trace)['missing_success_evidence']
    for row in rows:
        row['pairs']=[['spoon','robot:/World/robot0/link7'],['spoon','robot:/World/robot0/link8']]
    assert not audit(scene,rows,trace)['missing_success_evidence']
    rows[-1]['pairs'].append(['ball_00','fixture:/World/Tabletop/finish/shape_0'])
    assert any(v['rule']=='ball_touched_other_surface' for v in audit(scene,rows,trace)['violations'])


def test_sliding_spoon_unheld_and_regrasping_at_goal_fails():
    from agentbenchmark.dynamic_contacts import audit
    from agentbenchmark.evaluation import evaluate as score
    scene=build('carry')
    def slide(t,poses):
        dx=.43*min(t,1.)
        dz=.04 if t>=1. else 0.
        for name in ('ball_00','spoon'):
            poses[name][0]+=dx
            poses[name][2]+=dz
    trace=fixture(scene,slide)
    fingers=[['spoon','robot:/World/robot0/link7'],['spoon','robot:/World/robot0/link8']]
    rows=[dict(tick=i,monitor_ready=True,pairs=fingers if f.t>=1 else []) for i,f in enumerate(trace.frames)]
    result=score(scene,trace,audit(scene,rows,trace))
    assert result['goal_retained'] and not result['left_spoon']
    assert result['score']==0 and not result['success']
    for row in rows:row['pairs']=fingers
    assert score(scene,trace,audit(scene,rows,trace))['success']


def test_goalkeeper_late_paddle_touch_cannot_claim_an_earlier_rebound():
    from agentbenchmark.dynamic_contacts import audit
    from agentbenchmark.evaluation import evaluate as score
    scene=build('goalkeeper')
    def rebound(t,p):p['ball_00']=[0,-.25 if t<1 else .1,.022,1,0,0,0]
    trace=fixture(scene,rebound)
    def result(tick,start):
        rows=[{'tick':i,'monitor_ready':True,'pairs':[]} for i in range(len(trace.frames))]
        rows[tick]['pairs']=[['paddle','ball_00'],['paddle','robot:/r/link7'],['paddle','robot:/r/link8']]
        return score(scene,trace,audit(scene,rows,trace,start_tick=start))
    assert result(6,2)['score']==1
    assert result(14,2)['score']==0
    assert result(6,8)['score']==0
