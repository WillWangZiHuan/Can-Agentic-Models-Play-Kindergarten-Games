import gzip
import json

import pytest

from agentbenchmark.contacts import replay_contacts
from agentbenchmark.evaluation import Frame, Trace, evaluate
from agentbenchmark.experiment_scoring import progress_card
from agentbenchmark.household_evaluation import sweep_transfers
from agentbenchmark.household_scenes import build


def test_replay_distinguishes_poured_spilled_and_recollected_crumbs(tmp_path):
    scene = build('sweep')
    # Archived captures used direct brush contact without resolved impulse evidence.
    scene.parameters.pop('sweep_transport_protocol')
    crumbs = scene.parameters['debris'][:4]
    bystander = scene.parameters['debris'][4]
    positions = {
        'brush': (.24, -.19, .006),
        'pan': (.13, -.17, .009),
        'air': (.30, -.19, .14),
        'bin': (.35, -.20, .011),
        'table': (.24, -.19, .006),
        'pile': (.24, -.19, .012),
    }
    routes = [
        ['brush', 'pan', 'air', 'bin'],
        ['brush', 'pan', 'table', 'brush', 'bin'],
        ['brush', 'pan', 'table', 'brush', 'pan', 'air', 'bin'],
        ['brush', 'pan', 'pile', 'air', 'bin'],
    ]
    frames, rows = [], []
    for tick in range(41):
        poses = {b.name: [*b.position, *b.q] for b in scene.bodies}
        pairs = [(tool, f'robot:/robot{hand}/link{finger}') for tool, hand in [('dustpan', 1), ('brush', 0)]
                 for finger in [7, 8]]
        for i, (name, route) in enumerate(zip(crumbs, routes)):
            site = route[min(tick, len(route) - 1)]
            x, y, z = positions[site]
            poses[name] = [x + i * .012, y, z, 1., 0., 0., 0.]
            if site == 'brush':
                pairs.extend([(name, 'brush'), (name, 'table')])
            elif site == 'pile':
                poses[bystander] = [x + i * .012, y, .006, 1., 0., 0., 0.]
                pairs.extend([(name, bystander), (bystander, 'table')])
            elif site != 'air':
                pairs.append((name, 'dustpan' if site == 'pan' else site))
        frames.append(Frame(tick * .1, poses, [[[2, 2, 2], [3, 3, 3]]]))
        rows.append(dict(tick=tick, pairs=pairs, events=[], monitor_ready=True))

    trace = Trace(frames, 1., .1, 'synthetic_fixture')
    recording = tmp_path / 'contacts.jsonl.gz'
    with gzip.open(recording, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    frozen = replay_contacts(scene, trace, recording)
    archived_result = evaluate(scene, trace, frozen)
    assert set(archived_result['disposed']) == set(crumbs)
    assert 'pan_transferred_to_bin' not in frozen
    with pytest.raises(ValueError, match='Replay the sweep contacts'):
        progress_card(scene, archived_result, frozen)

    with gzip.open(recording, 'rt') as stream:
        confirmed = sweep_transfers(scene, trace, (json.loads(line) for line in stream))
    assert confirmed == {crumbs[0], crumbs[2]}
    card = progress_card(scene, archived_result, {**frozen, 'pan_transferred_to_bin': confirmed})
    assert card['raw_score'] == 4
    assert card['progress'] == pytest.approx((4 + 2) / 24)
    assert card['components']['disposed'] == 2
    assert card['complete'] is False
    with pytest.raises(ValueError, match='Missing sweep transfer evidence'):
        sweep_transfers(scene, trace, rows[:-1])
    frames[-1].poses[crumbs[0]][0] = .26
    assert sweep_transfers(scene, trace, rows) == {crumbs[2]}


@pytest.mark.parametrize('case', ['driven', 'stationary', 'no_grip', 'hand_reload', 'bin_contact',
                                  'reversed_force', 'handle', 'wrong_order', 'expired',
                                  'resting_brush_in_pan', 'brush_outside_pan', 'grounded_in_pan',
                                  'airborne_brush_to_bin', 'pan_unheld_before_pour', 'bin_rim',
                                  'same_hand', 'pinched_brush_head', 'pinched_pan_wall', 'grazed_wall'])
def test_pile_must_follow_a_held_bristle_stroke_through_the_pan(case,tmp_path):
    from agentbenchmark.household_evaluation import HouseholdState
    scene = build('sweep')
    scene.parameters['sweep_handle_colliders'] = {'brush':'shape_1', 'dustpan':'shape_5'}
    donor, receiver = scene.parameters['debris'][:2]
    frames, rows = [], []
    dt = .004
    capture_tick = 26 if case == 'expired' else 9
    def event(a, b, impulse, collider='shape_0'):
        return dict(actors=[a,b], colliders=['/World/'+a+'/'+collider,'/World/'+b+'/shape_0'],
                    actual_contact=True, points=[{'impulse_Ns':[0.,-impulse,0.]}])
    for tick in range(815 if case=='driven' else 315):
        poses = {b.name:[*b.position,*b.q] for b in scene.bodies}
        pan_arm = 0 if case == 'same_hand' else 1
        pairs = [('dustpan', f'robot:/robot{pan_arm}/link{i}') for i in (7,8)
                 if case != 'pan_unheld_before_pour' or tick <= capture_tick]
        if case != 'no_grip':
            pairs.extend(('brush', f'robot:/robot0/link{i}') for i in (7,8))
        progress = 0. if case == 'stationary' else min(tick,8)*.0014
        poses['brush'][:3] = [.13,-.251+progress,.006]
        poses[donor][:3] = [.13,-.241+progress,.005]
        poses[receiver][:3] = [.13,-.234+progress,.005]
        events = []
        for tool, finger in pairs:
            handle = scene.parameters['sweep_handle_colliders'][tool]
            if case == 'pinched_brush_head' and tool == 'brush':handle='shape_0'
            if case == 'pinched_pan_wall' and tool == 'dustpan':handle='shape_2'
            e = event(tool, finger, .001, handle)
            if case == 'grazed_wall' and finger.endswith('robot0/link7') and 2 <= tick <= 5:
                events.append({**e, 'actual_contact':False, 'event':'lost'})
                e = event(tool, finger, .001, 'shape_0')
            events.append(e)
        seed = 5 <= tick <= 8 if case == 'wrong_order' else 1 <= tick <= 4
        if seed:
            events.append(event('brush', donor, .00001, 'shape_0' if case=='handle' else 'shape_2'))
            pairs.append(('brush', donor))
        transmission = 1 <= tick <= 4 if case == 'wrong_order' else 5 <= tick <= 8
        if transmission:
            events.append(event(donor, receiver, -.00001 if case=='reversed_force' else .00001))
            pairs.append((donor,receiver))
            if case == 'bin_contact':
                pairs.append(('bin',receiver))
            if case == 'hand_reload':
                pairs.append((receiver,'robot:/robot0/link6'))
        if tick == capture_tick and case != 'airborne_brush_to_bin':
            poses[receiver][:3] = [.13,-.200,.009]
            pairs.append(('dustpan',receiver))
        elif tick == capture_tick:
            poses[receiver][:3] = [.24,-.20,.15]
        extra_contact = case in ('resting_brush_in_pan', 'brush_outside_pan', 'grounded_in_pan')
        if case == 'pan_unheld_before_pour' and capture_tick < tick <= capture_tick+16:
            poses[receiver][:3] = [.13,-.200,.009]
            pairs.append(('dustpan',receiver))
        elif extra_contact and capture_tick < tick <= capture_tick+16:
            poses[receiver][:3] = [.13,-.200,.009]
            pairs.append(('brush',receiver))
            if case != 'brush_outside_pan':
                pairs.append(('dustpan',receiver))
            if case == 'grounded_in_pan':
                pairs.extend([(receiver,donor),(donor,'table')])
        elif tick > capture_tick:
            poses[receiver][:3] = [.35,-.132,.121] if case == 'bin_rim' else [.35,-.20,.011]
            pairs.append(('bin',receiver))
        frames.append(Frame(tick*dt,poses,[[[2,2,2],[3,3,3]]]))
        rows.append(dict(tick=tick,pairs=pairs,events=events,monitor_ready=True))
    trace=Trace(frames,.2,dt,'synthetic_fixture')
    state=HouseholdState(scene,dt)
    for frame,row in zip(frames,rows):
        state.update(frame,row)
    assert (receiver in state.pan_collected)==(case in ('driven','grazed_wall','resting_brush_in_pan','brush_outside_pan',
                                                       'grounded_in_pan','pan_unheld_before_pour','bin_rim'))
    assert (receiver in sweep_transfers(scene,trace,rows))==(case in ('driven','grazed_wall','resting_brush_in_pan'))
    if case=='driven':
        path=tmp_path/'contacts.jsonl.gz'
        with gzip.open(path,'wt') as stream:
            for row in rows:stream.write(json.dumps(row)+'\n')
        contact_report=replay_contacts(scene,trace,path)
        assert contact_report['pan_transferred_to_bin']==[receiver]
        assert evaluate(scene,trace,contact_report)['disposed']==[receiver]


@pytest.mark.parametrize('case', ['stacked', 'lateral', 'downward', 'floor_graze', 'resting_on_table',
                                  'bin_braced', 'outside', 'unbrushed_lower', 'brush_only', 'released_pan'])
def test_pan_stack_needs_eligible_crumbs_and_upward_support_from_the_held_pan(case):
    from agentbenchmark.sweep_pan_load import PanLoad

    scene = build('sweep')
    scene.parameters['pan_rim_m'] = .028
    lower, upper, extra = scene.parameters['debris'][:3]
    masses = {n: scene.mapping()[n].mass_properties()[0] for n in scene.parameters['debris']}
    load = PanLoad(scene, .004, masses)
    poses = {b.name: [*b.position, *b.q] for b in scene.bodies}
    px, py, _ = poses['dustpan'][:3]
    poses[lower][:3] = [px, py, .006]
    poses[upper][:3] = [px + (.10 if case == 'outside' else 0.), py, .014]
    frame = Frame(.004, poses, [])
    pairs = [(lower, 'dustpan')]
    if case == 'brush_only':
        pairs.append((upper, 'brush'))
    else:
        pairs.append((lower, upper))
    if case == 'resting_on_table':
        pairs.extend([(lower, extra), (extra, 'table')])
    if case == 'bin_braced':
        pairs.extend([(lower, extra), (extra, 'bin')])
    neighbors = {}
    for a, b in pairs:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    middle = [1e-5, 0., 0.] if case == 'lateral' else [0., 0., -1e-5 if case == 'downward' else 1e-5]
    floor = [1e-5,0.,0.] if case == 'floor_graze' else [0.,0.,2e-5]
    def force(upper_body, lower_body, impulse):
        return {'actors':[upper_body,lower_body], 'actual_contact':True, 'points':[{'impulse_Ns':impulse}]}
    events = [force(lower, 'dustpan', floor)]
    if case != 'brush_only':
        events.append(force(upper, lower, middle))
    row = {'tick':1, 'events':events}
    brushed = {upper} if case == 'unbrushed_lower' else {lower, upper}
    loaded, _ = load.update(frame,row,neighbors,brushed,True,case!='released_pan')
    assert (upper in loaded) == (case == 'stacked')
    if case == 'stacked':
        assert load.stack_evidence[upper]['lower'] == [lower]


@pytest.mark.parametrize('crumb_count', [2, 3])
def test_bristle_impulse_reaches_the_end_of_a_moving_pile(crumb_count):
    from agentbenchmark.sweep_pushes import BrushPushes

    scene = build('sweep')
    chain = ['brush', *scene.parameters['debris'][:crumb_count]]
    bristle = scene.parameters['brush_bristle_colliders'][0]
    state = BrushPushes(scene, .004)
    for tick in range(3):
        poses = {b.name: [*b.position, *b.q] for b in scene.bodies}
        poses['dustpan'][:3] = [.13, -.19, .009]
        for index, actor in enumerate(chain):
            poses[actor][:3] = [.13, -.26 + index * .01 + tick * .002, .006]
        events = []
        neighbors = {}
        for previous, current in zip(chain, chain[1:]):
            neighbors.setdefault(previous, set()).add(current)
            neighbors.setdefault(current, set()).add(previous)
            collider = bristle if previous == 'brush' else 'shape_0'
            events.append(dict(actors=[previous, current], actual_contact=True,
                               colliders=[previous + '/' + collider, current + '/shape_0'],
                               points=[{'impulse_Ns': [0., -.001, 0.]}]))
        state.update(Frame(tick * state.dt, poses, []), dict(tick=tick, events=events), neighbors, True, True)
    assert state.evidence[chain[-1]]['path'] == chain
