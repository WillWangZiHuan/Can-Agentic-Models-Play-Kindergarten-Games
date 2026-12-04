import math

import numpy as np
import pytest

from agentbenchmark.challenge_evaluation import angle, audit, evaluate, spot
from agentbenchmark.challenge_scenes import NAMES, build
from agentbenchmark.evaluation import Frame, Trace
from agentbenchmark.geometry import quat


def sample(scene,t):
    return Frame(t,{b.name:[*b.position,*b.q] for b in scene.bodies},[[[2,2,2],[3,3,3]]])


def recording(task,change=None,end=2,contact_events=None):
    scene=build(task)
    dt=.05
    frames=[]
    rows=[]
    for i in range(round((end+3)/dt)+1):
        f=sample(scene,i*dt)
        pairs=change(f,scene) if change else []
        frames.append(f)
        events=[dict(actors=['platform','new_0'],actual_contact=True,points=[{'impulse_Ns':[0.,0.,dt]}])
                for a,b in pairs if {a,b}=={'new_0','platform'}]
        for a,b in pairs:
            if a=='crate' and b.startswith('roller_'):
                events.append(dict(actors=[a,b],actual_contact=True,points=[{'impulse_Ns':[0.,0.,dt]}]))
        if contact_events:
            events=contact_events(i,events)
        rows.append(dict(tick=i,monitor_ready=True,pairs=pairs,events=events))
    trace=Trace(frames,end,dt,'synthetic_fixture')
    contacts=audit(scene,trace,rows)
    return contacts,evaluate(scene,trace,contacts)


def test_valid_mirror_ray_and_arm_occlusion():
    scene=build('mirror')
    f=sample(scene,0)
    # The flat mirror is centered where the fixed ray crosses z=.054.
    f.poses['mirror'][:3]=[0,-.39+(.26-.054)*4/3,.05]
    assert spot(scene.parameters,f)==pytest.approx([0,.10,.2155],abs=.001)
    f.robot_boxes=[[[0,-.09,.025],[.01,-.04,.15]]]
    assert spot(scene.parameters,f) is None
    f.robot_boxes=[]
    f.poses['mirror'][0]=.055
    assert spot(scene.parameters,f) is None


def test_static_mirror_and_stationary_pendulums_score_zero():
    for task in ('mirror','pendulums'):
        report,result=recording(task)
        assert report['valid_seconds']==0 and result['score']==0
    def stationary(f,scene):
        for i in range(2):
            f.poses[f'pendulum_{i}'][3:]=quat((0,1,0),.35)
        return []
    assert recording('pendulums',stationary)[1]['score']==0


def test_phase_direction_and_grasp():
    def motion(f,scene,sign=1,contacts=None):
        for i in range(2):
            from agentbenchmark.dynamic_motion import reference_angle
            theta=reference_angle(scene.parameters,f.t)*(sign if i else 1)
            f.poses[f'pendulum_{i}'][3:]=quat((0,1,0),theta)
            assert angle(f.poses[f'pendulum_{i}'])==pytest.approx(theta)
        if contacts is not None:return contacts
        return [['pendulum_1','robot:/robot0/link7']] if f.t==.05 else []
    assert recording('pendulums',motion)[1]['score']>.08
    assert recording('pendulums',lambda f,s:motion(f,s,-1))[1]['score']==0
    assert recording('pendulums',lambda f,s:motion(f,s,contacts=[['pendulum_0','robot:/robot0/link7']]))[1]['score']==0
    for pairs in ([], [['pendulum_1', 'robot:/robot1/link8']]):
        report, result = recording('pendulums', lambda f, s: motion(f, s, contacts=pairs))
        assert report['valid_seconds'] == result['score'] == 0


def test_water_band_and_fixed_time_denominator():
    assert recording('bins')[1]['score']==pytest.approx(2/18)
    assert recording('bins',end=0)[1]['score']==0
    report,neutral=recording('bins',end=18)
    assert not neutral['success']
    assert np.max(np.abs(report['mass_residual_ml']))<1e-7
    assert report['seconds_over_centered']==0
    centered=report['valid_seconds']
    def steer(f,s):
        p=s.parameters
        phase=math.pi*f.t/p['drain_half_period_s']
        f.poses['splitter'][3:]=quat((0,1,0),-.78*p['full_split_angle_rad']*math.tanh(5*math.cos(phase)))
        return []
    report,steered=recording('bins',steer,end=18)
    assert report['centered_valid_seconds']==centered
    assert report['seconds_over_centered']==pytest.approx(report['valid_seconds']-centered)
    assert steered['score']>.99
    assert sum(report['feed_ml'])==pytest.approx(18*69)
    assert np.max(np.abs(report['mass_residual_ml']))<1e-7


def test_pedestal_requires_only_designated_foot_to_be_exchanged():
    scene=build('pedestal')
    bodies=scene.mapping()
    assert len(scene.bodies)==8
    for name in ['new_0',*scene.parameters['retained_feet']]:
        assert bodies[name].parts==bodies['old_0'].parts
        assert bodies[name].color==bodies['old_0'].color
    assert bodies['cargo_0'].position[:2]==bodies['platform'].position[:2]
    def exchanged(f,s):
        pairs=[['cargo_0','platform']]
        f.poses['new_0'][:2]=f.poses['old_0'][:2]
        f.poses['old_0'][1]=-.40
        for name in ['new_0',*s.parameters['retained_feet']]:
            pairs.extend([[name,'platform'],[name,'table']])
        return pairs
    assert recording('pedestal',exchanged)[1]['score']==1
    singleton,result=recording('pedestal',exchanged,contact_events=lambda i,e:e if i==99 else [])
    assert singleton['new_foot_mean_upward_force_N']>.01
    assert 0<singleton['new_foot_loaded_fraction']<.5 and not result['success']
    assert recording('pedestal')[1]['score']==0
    def moved(f,s):
        pairs=exchanged(f,s)
        f.poses['rear_left'][0]+=.020
        return pairs
    assert not recording('pedestal',moved)[1]['success']
    def unseated(f,s):
        return [pair for pair in exchanged(f,s) if pair!=['rear_left','platform']]
    assert not recording('pedestal',unseated)[1]['success']


def test_unsupported_crate_and_wrong_contact_clock():
    report,result=recording('rollers',lambda f,s:[['crate','table']])
    assert {v['rule'] for v in report['violations']}=={'crate_without_grounded_roller','crate_touched_table_or_obstacle'}
    for task in NAMES:
        scene=build(task)
        with pytest.raises(ValueError):
            audit(scene,Trace([sample(scene,0)],0,.05,'synthetic_fixture'),[])


def test_rollers_touching_table_en_route_cannot_score_at_goal():
    def relay(f, scene, touch_table):
        p = scene.parameters
        direction = math.copysign(1, p['goal_x'] - p['start_x'])
        x = p['start_x'] + min(f.t / 2, 1) * (p['goal_x'] - p['start_x'])
        f.poses['crate'][0] = x
        f.poses['roller_1'][0] = x
        pairs = [['crate', 'roller_1'], ['roller_1', 'table']]
        f.poses['roller_0'][0] = x + direction * (.04 if f.t >= 1.2 else -.04)
        if f.t < .8 or f.t >= 1.2:
            pairs += [['crate', 'roller_0'], ['roller_0', 'table']]
        if touch_table and f.t == 1.5:
            pairs.append(['crate', 'fixture:/World/envs/env_0/Table/material_0122'])
        return pairs

    report, valid = recording('rollers', lambda f, s: relay(f, s, False))
    assert report['recycled'] == ['roller_0']
    assert valid['success'] and valid['score'] == 1
    no_load,invalid=recording('rollers',lambda f,s:relay(f,s,False),contact_events=lambda i,e:[])
    assert not invalid['success'] and not no_load['recycled']
    from agentbenchmark.experiment_scoring import progress_card
    no_recycle=dict(report,recycled=[])
    missing_relay=progress_card(build('rollers'),dict(valid,score=.99,success=False),no_recycle)
    assert missing_relay['progress']==pytest.approx(2/3) and not missing_relay['complete']
    report, invalid = recording('rollers', lambda f, s: relay(f, s, True))
    assert report['violations'] == [{'rule': 'crate_touched_table_or_obstacle', 'tick': 30}]
    assert not invalid['success'] and invalid['score'] == 0
    assert invalid['state_only_score'] == 1


def test_hollow_roller_and_constant_water_supply():
    roller=build('rollers').mapping()['roller_0']
    r,length=roller.parts[0].size
    mass,_,inertia=roller.mass_properties()
    assert mass==pytest.approx(math.pi*(r*r-roller.bore_radius**2)*length*roller.density)
    assert inertia[2,2]==pytest.approx(.5*mass*(r*r+roller.bore_radius**2))
    scene=build('bins')
    assert [j['body'] for j in scene.joints]==['splitter']
    from agentbenchmark.water_tanks import WaterTanks
    water=WaterTanks(scene.parameters)
    for tick,angle in enumerate([-.24,0.,.24]):
        water.step(tick*.004,.004,angle)
        assert water.in_rate.sum()==pytest.approx(69e-6)
        assert water.in_rate[1]==pytest.approx(tick*69e-6/2)


def test_displayed_path_stops_at_first_obstruction_on_each_leg():
    from agentbenchmark.challenge_optics import optical_path
    scene=build('mirror')
    f=sample(scene,0)
    p=scene.parameters
    source=np.array(p['source'])
    hit,end,illuminated=optical_path(p,f)
    assert end==pytest.approx(illuminated)
    assert end[1]==pytest.approx(p['screen_y'])
    normal=np.array([0,0,1.])
    incident=(hit-source)/np.linalg.norm(hit-source)
    reflected=(end-hit)/np.linalg.norm(end-hit)
    assert reflected==pytest.approx(incident-2*np.dot(incident,normal)*normal)
    def box_at(point):return [(point-.006).tolist(),(point+.006).tolist()]
    f.robot_boxes=[box_at((source+hit)/2)]
    shortened,other,spot_on_screen=optical_path(p,f)
    assert np.linalg.norm(shortened-source)<np.linalg.norm(hit-source)
    assert other is None and spot_on_screen is None
    f.robot_boxes=[box_at((end+hit)/2)]
    first,second,spot_on_screen=optical_path(p,f)
    assert first==pytest.approx(hit)
    assert np.linalg.norm(second-hit)<np.linalg.norm(end-hit)
    assert spot_on_screen is None
    f.robot_boxes=[]
    f.poses['mirror'][0]=.25
    terminal,second,spot_on_screen=optical_path(p,f)
    assert terminal[2]<=.0541 and second is None and spot_on_screen is None
