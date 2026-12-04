import numpy as np
import pytest

from agentbenchmark.dynamic_evaluation import goal_crossing
from agentbenchmark.dynamic_registry import build, NAMES
from agentbenchmark.dynamic_scenes import QUALIFIED_SHOTS
from agentbenchmark.geometry import rotation


def initial_condition(scene):
    parameters={key:value for key,value in scene.parameters.items() if key!='seed'}
    return ([(b.name,tuple(b.position),tuple(b.q),tuple(b.color)) for b in scene.bodies],parameters)


@pytest.mark.parametrize('task',sorted(NAMES))
def test_seed_changes_physical_initial_condition_and_replays(task):
    conditions=[initial_condition(build(task,seed)) for seed in range(9)]
    assert conditions[7]==initial_condition(build(task,7))
    assert any(condition!=conditions[0] for condition in conditions[1:])


def test_each_shot_variant_turns_player_and_real_leg_and_cycles():
    directions=set()
    for seed,case_id in enumerate(QUALIFIED_SHOTS):
        scene=build('goalkeeper',seed)
        bodies=scene.mapping()
        p=scene.parameters
        assert case_id==p['shot_case_id']==build('goalkeeper',seed+len(QUALIFIED_SHOTS)).parameters['shot_case_id']
        direction=p['launch_direction_xy']
        np.testing.assert_allclose((rotation(bodies['launcher_player'].q)@[0,-1,0])[:2],direction)
        np.testing.assert_allclose(bodies['launcher'].position,bodies['launcher_player'].position)
        directions.add(tuple(direction))
    assert len(directions)==len(QUALIFIED_SHOTS)


def test_score_requires_whole_ball_in_physical_aperture():
    p=build('goalkeeper',0).parameters
    assert goal_crossing(p,[0,-.31,.022],[0,-.34,.022]) is None
    for x,z,inside in [(0,.022,True),(.101,.022,False),(0,.103,False),(0,-.02,False)]:
        assert goal_crossing(p,[x,-.31,z],[x,-.36,z])[2] is inside


def test_rods_reverse_along_the_existing_holes():
    baseline=build('rods',0).mapping()
    for b in build('rods',9).bodies:
        if b.role=='rod':
            assert b.position==baseline[b.name].position
            axis=rotation(b.q)[:,2]
            assert abs(axis@rotation(baseline[b.name].q)[:,2])==pytest.approx(1.)


@pytest.mark.parametrize('task',['tower','cantilever','rocker','grocery','sweep','curling'])
def test_seeded_stock_is_separated_and_on_table(task):
    from itertools import combinations
    from agentbenchmark.geometry import corners
    for seed in range(32):
        scene=build(task,seed)
        if task=='grocery':items=scene.parameters['items']
        elif task=='sweep':items=scene.parameters['debris']
        elif task=='curling':items=scene.parameters['pucks']
        else:items=[b.name for b in scene.bodies if b.role=='material']
        bounds=[]
        for name in items:
            verts=corners(scene.mapping()[name])
            lo,hi=verts.min(0),verts.max(0)
            assert -.70<=lo[0]<=hi[0]<=.70 and -.60<=lo[1]<=hi[1]<=.50
            if task=='grocery':
                from robotower.motion_limits import TCP_BOUNDS
                assert np.all(lo[:2]>=TCP_BOUNDS[0,:2]) and np.all(hi[:2]<=TCP_BOUNDS[1,:2])
                if name=='eggs':
                    # A broadside right-hand pickup must clear the sack beside the carton.
                    assert lo[0]>corners(scene.mapping()['bag'])[:,0].max()
            if task=='tower':
                zone_lo,zone_hi=scene.parameters['build_zone']['xy_bounds_m']
                assert np.any(hi[:2]<zone_lo) or np.any(lo[:2]>zone_hi)
            bounds.append((lo[:2],hi[:2]))
        for (lo1,hi1),(lo2,hi2) in combinations(bounds,2):
            assert np.any(hi1<lo2) or np.any(hi2<lo1),(task,seed)


def test_seeded_train_starts_on_its_motor_and_keeps_cargo_in_wagon():
    from agentbenchmark.dynamic_motion import motor_poses
    baseline=build('train',0)
    for seed in range(32):
        scene=build('train',seed)
        bodies=scene.mapping()
        for name,target in motor_poses(scene,0.).items():
            np.testing.assert_allclose([*bodies[name].position,*bodies[name].q],target)
        for name in scene.parameters['unload_cargo']:
            actual=np.subtract(bodies[name].position,bodies['wagon_unload'].position)
            expected=np.subtract(baseline.mapping()[name].position,baseline.mapping()['wagon_unload'].position)
            np.testing.assert_allclose(actual,expected,atol=1e-10)


def test_seeded_changes_preserve_local_support_and_scoring_coordinates():
    baseline=build('jenga',0)
    nominal_carry=build('carry',0).mapping()
    for seed in range(32):
        scene=build('jenga',seed)
        dx,dy=np.subtract(scene.parameters['center_xy_m'],baseline.parameters['center_xy_m'])
        for b in scene.bodies:
            expected=[dx,dy,0.] if b.role=='material' else [0.,0.,0.]
            np.testing.assert_allclose(np.subtract(b.position,baseline.mapping()[b.name].position),expected,atol=1e-10)
        carry=build('carry',seed)
        bodies=carry.mapping()
        for name in ('ball_00','spoon_rest'):
            np.testing.assert_allclose(np.subtract(bodies[name].position,bodies['spoon'].position),
                                       np.subtract(nominal_carry[name].position,nominal_carry['spoon'].position))
        np.testing.assert_allclose(bodies['finish'].position[:2],carry.parameters['finish_center_xy_m'])


def test_concurrent_automatic_shots_exhaust_a_deck(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from agentbenchmark.episode_seed import automatic_seed
    size=len(QUALIFIED_SHOTS)
    with ThreadPoolExecutor(4) as pool:
        seeds=list(pool.map(lambda _:automatic_seed('goalkeeper',tmp_path),range(size)))
    assert sorted(s%size for s in seeds)==list(range(size))
    previous=automatic_seed('goalkeeper',tmp_path)%size
    for i in range(2*size):
        current=automatic_seed('goalkeeper',tmp_path)%size
        assert current!=previous
        previous=current


def test_seeded_targets_match_physical_objects():
    from agentbenchmark.challenge_evaluation import target
    from agentbenchmark.dynamic_scenes import GREEN
    for seed in range(16):
        wipe=build('wipe',seed)
        for name in ('plate','mug','spoon'):
            body=wipe.mapping()[name]
            np.testing.assert_allclose(wipe.parameters['restore_poses'][name],[*body.position,*body.q])
        for i,name in enumerate(('plate','mug')):
            np.testing.assert_allclose(wipe.parameters['stain_centers_xy_m'][i],wipe.mapping()[name].position[:2])
        catch=build('catch',seed)
        assert len(catch.parameters['balls'])==7
        green=[name for name in catch.parameters['balls'] if catch.mapping()[name].color==GREEN]
        assert green==catch.parameters['green'] and len(green)==4
        bins=build('bins',seed)
        assert bins.parameters['level_band_m'][0]<bins.parameters['initial_level_m']<bins.parameters['level_band_m'][1]
        mirror=build('mirror',seed)
        p=mirror.parameters
        for t in np.linspace(0,p['horizon_s'],100):
            pt=target(p,t)
            assert abs(pt[0])+p['target_radius']<=p['screen_half_size'][0]
            assert abs(pt[2]-p['screen_center_z'])+p['target_radius']<=p['screen_half_size'][1]


def test_randomized_relay_keeps_a_clear_straight_route():
    from agentbenchmark.geometry import corners
    for seed in range(32):
        scene=build('rollers',seed)
        p=scene.parameters
        bodies=scene.mapping()
        crate=bodies['crate']
        assert crate.position[:2]==(p['start_x'],p['goal_y'])
        assert p['start_x']==-p['goal_x']
        for name in ('roller_0','roller_1','roller_2'):
            assert bodies[name].position[1]==crate.position[1]
        assert 'bollard' not in bodies
        assert np.all(np.ptp(corners(crate)[:,:2],axis=0)/2 < p['goal_half_size'])


@pytest.mark.parametrize(('task','actor'),[('catch','ball_00'),('goalkeeper','ball_00'),
                                         ('train','unload_cargo_00'),('carry','ball_00'),
                                         ('bins','splitter')])
def test_predecision_screen_rejects_missing_starting_piece(task,actor):
    from types import SimpleNamespace
    from agentbenchmark.initialization import setup_failures
    scene=build(task,19)
    poses={b.name:[*b.position,*b.q] for b in scene.bodies}
    frame=SimpleNamespace(poses=poses)
    assert not setup_failures(scene,frame)
    if task=='bins':
        from agentbenchmark.geometry import quat
        poses[actor][3:]=quat((0,1,0),.24)
    else:
        poses[actor][0]+=.25
    assert setup_failures(scene,frame)
