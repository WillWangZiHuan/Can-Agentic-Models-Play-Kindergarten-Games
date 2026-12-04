"""Adversarial measured-state fixtures, NOT physics demonstrations."""
from copy import deepcopy
import math
import numpy as np
import pytest
from agentbenchmark.scenes import build
from agentbenchmark.geometry import quat
from agentbenchmark.evaluation import Frame,Trace,evaluate

REMOTE=[[[2.,2.,2.],[2.1,2.1,2.1]]]


def trace(scene,seconds=5.,decision=2.,dt=.1,edit=None,trigger=None):
    initial={b.name:[*b.position,*b.q] for b in scene.bodies};frames=[]
    for t in np.arange(round(seconds/dt)+1)*dt:
        f=Frame(float(t),deepcopy(initial),deepcopy(REMOTE))
        if edit: edit(f)
        frames.append(f)
    return Trace(frames,decision,dt,'synthetic_fixture',trigger)


@pytest.mark.parametrize('task',['tower','jenga','cantilever','rods','rocker','domino'])
def test_noop_is_not_native_success(task):
    result=evaluate(build(task),trace(build(task)))
    assert result['native_task_accepted'] is False
    assert result['trace_source']=='synthetic_fixture'
    if task!='tower':assert result['score']==0


def test_tower_peak_counts_held_material_but_excludes_terminal_settling():
    scene = build('tower')
    body = next(b for b in scene.bodies if b.role == 'material')
    def edit(frame):
        if frame.t == 1.:
            frame.poses[body.name][2] = .6
            frame.robot_boxes = [[[-1., -1., .5], [1., 1., .7]]]
        if frame.t == 3.:
            frame.poses[body.name][2] = .9
    result = evaluate(scene, trace(scene, edit=edit))
    from agentbenchmark.geometry import corners
    expected = corners(body, [*body.position[:2], .6, *body.q])[:, 2].max()
    assert result['peak_height_m'] == pytest.approx(expected)
    assert result['peak_physics_step'] == 10
    assert result['submission_height_m'] == result['score'] < result['peak_height_m']


@pytest.mark.parametrize('corruption',['nan','missing_body','missing_robot','time_gap','move_fixture','bad_quaternion','short_settle'])
def test_invalid_evidence_is_error_not_zero_score(corruption):
    s=build('rods');t=trace(s)
    if corruption=='nan':t.frames[-1].poses['rod_00'][0]=float('nan')
    if corruption=='missing_body':del t.frames[-1].poses['rod_00']
    if corruption=='missing_robot':t.frames[-1].robot_boxes=[]
    if corruption=='time_gap':del t.frames[10]
    if corruption=='move_fixture':t.frames[-1].poses['table'][0]+=.1
    if corruption=='bad_quaternion':t.frames[-1].poses['rod_00'][3:]=[0,0,0,0]
    if corruption=='short_settle':t.decision_end=3.
    with pytest.raises(ValueError):evaluate(s,t)


def rod_edit(removed,lost):
    def edit(f):
        if f.t>=1:
            for i in range(removed):f.poses[f'rod_{i:02d}'][:3]=[-.4,.2+i*.017,.02]
        if f.t>=3: # Delayed loss AFTER submit, not forgiven.
            for i in range(lost):f.poses[f'ball_{i:02d}'][2]=.03
    return edit


@pytest.mark.parametrize('removed,lost,expected',[(0,0,0),(4,0,4),(6,1,5),(8,3,4),(12,6,0)])
def test_confirmed_rod_score_and_delayed_loss(removed,lost,expected):
    s=build('rods');r=evaluate(s,trace(s,edit=rod_edit(removed,lost)))
    assert r['score']==expected
    assert len(r['lost'])==lost


def test_reinserted_rod_and_bounced_ball_not_recounted():
    s=build('rods')
    def edit(f):
        if 1<=f.t<3:f.poses['rod_00'][0]=-.5
        if f.t>=1:f.poses['rod_01'][0]=-.5
        if 2.5<=f.t<2.8:f.poses['ball_00'][2]=.03
    r=evaluate(s,trace(s,edit=edit))
    assert r['removed']==['rod_01'] and r['lost']==['ball_00']
    assert r['score']==pytest.approx(5/6)


@pytest.mark.parametrize('xy,quaternion,expected',[
    ((.071,.071),(1,0,0,0),1),
    ((.060,.060),(1,0,0,0),0),
    ((.15,0),(2**-.5,0,2**-.5,0),0),
])
def test_cylindrical_rod_clearance_uses_whole_projected_shape(xy,quaternion,expected):
    scene=build('rods');center=scene.parameters['container_center_xy_m']
    def edit(f):
        f.poses['rod_00']=[center[0]+xy[0],center[1]+xy[1],.20,*quaternion]
    result=evaluate(scene,trace(scene,edit=edit))
    assert result['score']==expected


def test_gripper_held_rod_not_accepted():
    s=build('rods')
    def edit(f):
        rod_edit(1,0)(f)
        if f.t>=2:f.robot_boxes=[[[-.55,.18,0],[-.25,.22,.05]]]
    assert evaluate(s,trace(s,edit=edit))['score']==0


def test_rod_penetration_and_floor_drop_only_forfeit_the_affected_rods():
    from agentbenchmark.contacts import audit_contacts
    scene=build('rods')
    def deposited(frame):
        rod_edit(4,0)(frame)
        if frame.t>=1:
            frame.poses['rod_02'][:3]=[.52,-1.22,-.712]
    record=trace(scene,edit=deposited,dt=.02)
    rows=[dict(tick=i,monitor_ready=True,pairs=[['rod_00','fixture:/World/envs/env_0/Table/collision'],
                   ['rod_03','rod_00'],['rod_01','table']],events=[]) for i in range(len(record.frames))]
    def enter(i,rod,link,depth):
        rows[i]['events'].append(dict(actors=[link,rod],actual_contact=True,
              colliders=['/arm/collider',f'/World/Tabletop/{rod}/shape_1'],
              points=[dict(separation_m=-depth)]))
    enter(4,'rod_00','robot:/arm/link8',.004) # One transient brush at the handle.
    enter(5,'rod_00','robot:/arm/link8',.0002)
    for i in (4,5):
        enter(i,'rod_01','robot:/arm/link8',.005)
    enter(6,'rod_02','robot:/arm/base_link',.020)
    a=audit_contacts(scene,rows,len(rows),round(record.decision_end/record.dt),dt=record.dt)
    result=evaluate(scene,record,a)
    assert result['removed']==['rod_00','rod_03'] and result['score']==2
    assert result['extracted_off_table']==['rod_02']
    assert result['excluded_for_penetration']==['rod_01','rod_02']


def bridge_pose(f):
    f.poses['wood_00']=[-.10,-.16,.035,1,0,0,0] # board top .025, extends 50mm


def test_cantilever_measures_fixed_edge_and_requires_release():
    s=build('cantilever');r=evaluate(s,trace(s,edit=bridge_pose))
    assert r['score']==pytest.approx(.05)
    def held(f):
        bridge_pose(f)
        if f.t>=2:f.robot_boxes=[[[-.12,-.19,.02],[-.08,-.13,.06]]]
    assert evaluate(s,trace(s,edit=held))['score']==0


def test_bridge_external_table_support_invalidates_component():
    s=build('cantilever')
    def edit(f):
        bridge_pose(f)
        f.poses['wood_01']=[-.04,-.16,.01,1,0,0,0]
        f.poses['wood_02']=[-.04,-.16,.02,1,0,0,0]
    result=evaluate(s,trace(s,edit=edit))
    assert result['score']==0 and result['table_bypass']


def domino_edit(scene,knock_good=False,wrong_order=False):
    poses=scene.parameters['intact_poses'];order=scene.parameters['order']
    def edit(f):
        if f.t>=.5:
            for n,p in poses.items():f.poses[n]=list(p)
        if knock_good and .8<=f.t<1.2:f.poses['domino_01'][3:]=quat((0,1,0),math.pi/2)
        if f.t>=3:
            sequence=list(reversed(order)) if wrong_order else order
            for i,n in enumerate(sequence):
                if f.t>=3+i*.15:f.poses[n][3:]=quat((0,1,0),math.pi/2)
    return edit


def test_repair_requires_trigger_and_forward_propagation():
    s=build('domino')
    t=trace(s,seconds=6,edit=domino_edit(s),trigger=3)
    r=evaluate(s,t)
    assert r['score']==1 and r['repair_ready'] and r['propagation_count']==20
    assert evaluate(s,trace(s,edit=lambda f:f.poses.update(deepcopy(s.parameters['intact_poses']))))['score']==0


@pytest.mark.parametrize('knock,reverse',[(False,False),(True,False),(False,True)])
def test_domino_score_invariant_to_unmarked_box_axis_reversal(knock,reverse):
    from agentbenchmark.geometry import corners
    s=build('domino')
    original=trace(s,seconds=6,edit=domino_edit(s,knock,reverse),trigger=3)
    reversed_axes=deepcopy(original)
    bodies=s.mapping()
    for before,after in zip(original.frames,reversed_axes.frames):
        for name in s.parameters['order']:
            # Right multiplication by a local 180-degree X turn only relabels
            # the vertices of this unmarked, COM-centred rectangular cuboid.
            w,x,y,z=after.poses[name][3:]
            after.poses[name][3:]=[-x,w,z,-y]
            a=corners(bodies[name],before.poses[name])
            b=corners(bodies[name],after.poses[name])
            distances=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1)
            assert distances.min(axis=1).max()<1e-12
    assert evaluate(s,reversed_axes)==evaluate(s,original)
    assert evaluate(s,reversed_axes)['score']==int(not knock and not reverse)


@pytest.mark.parametrize('knock,reverse',[(True,False),(False,True)])
def test_knock_then_repair_and_reverse_propagation_rejected(knock,reverse):
    s=build('domino');r=evaluate(s,trace(s,seconds=6,edit=domino_edit(s,knock,reverse),trigger=3))
    assert r['score']==0
    if knock:assert 'domino_01' in r['good_tiles_toppled']


def test_slight_wobble_not_false_failure():
    s=build('domino');edit=domino_edit(s)
    def wobble(f):
        edit(f)
        if .8<=f.t<1.:f.poses['domino_01'][3:]=quat((0,1,0),math.radians(8))
    assert evaluate(s,trace(s,seconds=6,edit=wobble,trigger=3))['score']==1


def test_good_tile_relocation_is_not_whole_route_rebuilding():
    s=build('domino');edit=domino_edit(s)
    def moved(f):
        edit(f)
        if .8<=f.t<1.2:f.poses['domino_01'][0]+=.03
    assert evaluate(s,trace(s,seconds=6,edit=moved,trigger=3))['score']==0


def test_rocker_scores_deck_relative_stability():
    s=build('rocker')
    from agentbenchmark.geometry import rotation
    def loaded(f):
        # Rigid goods/deck move together: legitimate co-motion, NOT an animation experiment.
        angle=.03*math.sin(f.t*2);q=quat((0,1,0),angle);R=rotation(q)
        pivot=np.array([0,-.06,.33]);origin=pivot-R@np.array([0,0,.14])
        f.poses['deck']=[*origin,*q]
        f.poses['cargo_0']=[*(origin+R@np.array([.03,0,.008+.035/2])),*q]
    r=evaluate(s,trace(s,edit=loaded))
    assert r['score']==1 and r['retained']==['cargo_0']


def test_rocker_goods_on_table_not_scored():
    s=build('rocker');assert evaluate(s,trace(s))['score']==0


def jenga_edit(s,partial=False,illegal=False):
    n='jenga_18_2' if illegal else 'jenga_09_2'
    def edit(f):
        if .5<=f.t<1.:f.poses[n][0]+=.02 if partial else .10
        if f.t>=1 and not partial:f.poses[n]=[0,-.1854,.2701,1,0,0,0]
    return edit


def test_jenga_full_round_and_partial_push_distinguished():
    s=build('jenga')
    result=evaluate(s,trace(s,decision=2,edit=jenga_edit(s)))
    assert result['score']==1,result
    assert evaluate(s,trace(s,edit=jenga_edit(s,partial=True)))['score']==0


def test_jenga_top_layer_extraction_illegal():
    s=build('jenga');r=evaluate(s,trace(s,edit=jenga_edit(s,illegal=True)))
    assert r['score']==0 and 'illegal_source_layer' in r['violations']


def test_jenga_bank_completed_round_before_ordinary_collapse():
    from agentbenchmark.experiment_scoring import progress_card
    scene=build('jenga');placed=jenga_edit(scene)
    def collapse(f):
        placed(f)
        if f.t>=2.2:
            for name in ('jenga_02_1','jenga_03_1'):
                f.poses[name][3:]=quat((1,0,0),math.pi/2)
                f.poses[name][0]+=.11
    recorded=trace(scene,seconds=6,decision=2.5,edit=collapse)
    rule='multiple_blocks_directly_supported'
    audit={'coverage_complete':True,'violations':[{'rule':rule,'tick':23}]}
    result=evaluate(scene,recorded,audit);card=progress_card(scene,result,audit)
    assert result['collapse_tick']==22 and result['score']==card['progress']==1
    assert card['violations']==[{'rule':'tower_toppled','source':'state'}]
    assert card['components']['contacts_after_collapse']==1
    audit['violations'][0]['tick']=20
    result=evaluate(scene,recorded,audit);card=progress_card(scene,result,audit)
    assert result['score']==card['progress']==0
    assert [v['rule'] for v in card['violations']]==[rule,'tower_toppled']
    assert len(card['components']['confirmed_placements'])==1


def test_illegal_extraction_before_later_collapse_remains_disqualifying():
    from agentbenchmark.experiment_scoring import progress_card
    scene=build('jenga');placed=jenga_edit(scene)
    def edit(f):
        placed(f)
        if f.t>=2.:
            f.poses['jenga_18_2'][0]+=.12
        if f.t>=2.2:
            f.poses['jenga_02_1'][3:]=quat((1,0,0),math.pi/2)
    audit={'coverage_complete':True,'violations':[]}
    outcome=evaluate(scene,trace(scene,seconds=6,decision=2.5,edit=edit),audit)
    card=progress_card(scene,outcome,audit)
    assert card['progress']==0 and len(card['components']['confirmed_placements'])==1
    assert {v['rule'] for v in card['violations']}=={'illegal_source_layer','tower_toppled'}


def test_jenga_last_placement_can_finish_settling_after_submit():
    s=build('jenga')
    def edit(f):
        if .5<=f.t<1.9:f.poses['jenga_09_2'][0]+=.10
        if f.t>=1.9:f.poses['jenga_09_2']=[0,-.1854,.2701,1,0,0,0]
    assert evaluate(s,trace(s,decision=2,edit=edit))['score']==1


def test_jenga_placement_can_settle_after_initial_small_motion():
    s=build('jenga');base=jenga_edit(s)
    def edit(f):
        base(f)
        if 1.<=f.t<1.5:
            f.poses['jenga_09_2'][0]=.003
    r=evaluate(s,trace(s,decision=2,edit=edit))
    assert r['score']==1
    assert r['rounds'][0]['time']>=1.9


def test_rotating_extracted_block_is_not_tower_collapse():
    s=build('jenga');base=jenga_edit(s)
    def edit(f):
        base(f)
        if .5<=f.t<1.:f.poses['jenga_09_2'][3:]=quat((1,0,0),math.pi/2)
    r=evaluate(s,trace(s,edit=edit))
    assert r['score']==1 and 'tower_toppled' not in r['violations']


def test_unstable_cantilever_is_not_peak_distance():
    s=build('cantilever')
    def edit(f):
        bridge_pose(f)
        if f.t>=4:f.poses['wood_00'][0]+=.01*math.sin(8*f.t)
    assert evaluate(s,trace(s,edit=edit))['score']==0


def test_floating_cantilever_has_no_support_score():
    s=build('cantilever')
    def edit(f):
        bridge_pose(f);f.poses['wood_00'][2]+=.05
    assert evaluate(s,trace(s,edit=edit))['score']==0


@pytest.mark.parametrize('task,material', [('cantilever','wood_00'), ('rocker','cargo_0')])
def test_scoring_requires_actual_support_throughout_settling(task,material):
    from agentbenchmark.contacts import audit_contacts
    scene = build(task)
    support = scene.parameters['support']
    def position(frame):
        if task == 'cantilever':
            bridge_pose(frame)
        else:
            x,y,z = frame.poses['deck'][:3]
            frame.poses[material] = [x+.03,y,z+.008+.035/2,1,0,0,0]
        frame.poses[material][2] += .0005
    sample = trace(scene, edit=position)
    assert evaluate(scene,sample)['score'] > 0
    rows = [{'tick':i,'monitor_ready':True,'pairs':[[material,'fixture:/World/Tabletop/'+support+'/shape_0']]}
            for i in range(len(sample.frames))]
    def scored():
        contacts = audit_contacts(scene,rows,len(rows),round(sample.decision_end/sample.dt),dt=sample.dt)
        return evaluate(scene,sample,contacts)['score']
    assert scored() > 0
    rows[-2]['pairs'] = []
    assert scored() == 0


def test_second_block_temporarily_extracted_during_first_round():
    scene=build('jenga')
    place=jenga_edit(scene)
    def edit(f):
        place(f)
        if .65<f.t<.85:f.poses['jenga_03_2'][0]+=.10
    result=evaluate(scene,trace(scene,edit=edit))
    assert result['score']==0 and 'multiple_blocks_removed' in result['violations']
