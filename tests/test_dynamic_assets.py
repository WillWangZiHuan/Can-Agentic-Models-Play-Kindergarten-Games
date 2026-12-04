"""Apparatus contracts that can be checked before GPU availability."""
import math
import numpy as np
import pytest
from agentbenchmark.dynamic_scenes import build,NAMES,stadium
from agentbenchmark.dynamic_motion import motor_poses,target_position
from agentbenchmark.geometry import rotation,corners,obbs,box_gap


@pytest.mark.parametrize('task',NAMES)
def test_reproducible_physical_inventory(task):
    scene=build(task,12)
    assert scene.to_dict()==build(task,12).to_dict()
    for b in scene.bodies:
        mass,center,inertia=b.mass_properties()
        assert np.isfinite(mass) and mass>0
        assert np.linalg.eigvalsh(inertia).min()>0
        assert corners(b)[:,2].min()>=-.051
    assert set(scene.parameters['kinematic'])<=set(scene.mapping())
    assert all(not scene.mapping()[n].static for n in scene.parameters['kinematic'])


def test_open_cup_does_not_contain_solid_cylinder_collider():
    scene=build('catch');cup=scene.mapping()['cup']
    # A ball in the bowl above its floor must not intersect a hidden filled collider.
    from agentbenchmark.dynamic_scenes import sphere
    ball=sphere('probe',(0,0,.04))
    local=[0,0,0,1,0,0,0]
    assert all(box_gap(a,b)>0 for a in obbs(cup,local) for b in obbs(ball))
    # Centre must be supported by a floor below, not fall through a hollow ring.
    assert any(p.kind=='cylinder' and p.size[1]==.006 for p in cup.parts)


def test_every_tool_has_an_initial_grip_inside_public_workspace():
    from robotower.motion_limits import TCP_BOUNDS
    for task in NAMES:
        for body in build(task).bodies:
            if body.role!='tool':continue
            handle=body.parts[-2] if body.name in ('cup','spoon') else body.parts[-1]
            grip=np.asarray(body.position)+handle.center+[0,0,.769]
            assert np.all(grip>=TCP_BOUNDS[0]) and np.all(grip<=TCP_BOUNDS[1]),task


def test_goalkeeper_dock_clears_touchline_and_preserves_seeded_layout():
    from robotower.motion_limits import TCP_BOUNDS
    from scripts.check_seeded_layouts import authored_layout_digest

    scene = build('goalkeeper', 1002)
    bodies = scene.mapping()
    paddle = bodies['paddle']
    touchline = corners(bodies['board_0'])[:, 0].min()
    for name in ('paddle', 'paddle_rest'):
        assert corners(bodies[name])[:, 0].max() < touchline - .05
    grip = np.asarray(paddle.position) + paddle.parts[-1].center
    assert grip[1] - TCP_BOUNDS[0][1] >= .06
    assert authored_layout_digest(scene.to_dict()).hex() == '595f7a135d04847ddafc3951a76fa2daaa5d9096a9a99b956148d0a964d47df1'


def test_stadium_seams_preserve_speed_and_direction():
    h=.18;r=.16;length=4*h+2*math.pi*r;eps=1e-6
    for s in [0,2*h,2*h+math.pi*r,4*h+math.pi*r,length]:
        before=np.array(stadium(s-eps));after=np.array(stadium(s+eps))
        assert np.linalg.norm(after[:2]-before[:2])==pytest.approx(2*eps,rel=1e-5)
        assert np.cos(after[2]-before[2])>1-1e-8
    assert np.allclose(stadium(0),stadium(length))


def test_machine_time_is_not_request_count():
    scene=build('train')
    a=motor_poses(scene,2.)
    # Querying again or partitioning elapsed time never mutates the machine state.
    motor_poses(scene,.5);motor_poses(scene,1.5)
    assert a==motor_poses(scene,2.)
    assert a!=motor_poses(scene,2.1)
    for t in [-1,float('nan'),float('inf')]:
        with pytest.raises(ValueError):motor_poses(scene,t)


def test_only_one_gate_releases_per_interval():
    s=build('catch');b=s.mapping()
    for index in range(7):
        poses=motor_poses(s,index*s.parameters['release_interval_s']+.3)
        assert [n for n,p in poses.items() if p[2]<b[n].position[2]-.03]==s.parameters['kinematic'][:index+1]


def test_gate_blades_clear_the_chute_and_actual_wall_slots():
    scene=build('catch');bodies=scene.mapping()
    for index,name in enumerate(scene.parameters['kinematic']):
        for t in np.linspace(index*scene.parameters['release_interval_s'],index*scene.parameters['release_interval_s']+.25,11):
            gate=obbs(bodies[name],motor_poses(scene,float(t))[name])
            for fixed in (body for body in scene.bodies if body.static):
                assert min(box_gap(a,b) for a in gate for b in obbs(fixed))>0


@pytest.mark.parametrize('task',NAMES)
def test_usd_preserves_material_physics_and_kinematic_scope(task,tmp_path):
    from pxr import Usd,UsdPhysics,UsdShade,UsdGeom
    from agentbenchmark.dynamic_assets import write_dynamic_scene
    scene=build(task,2);path=write_dynamic_scene(scene,tmp_path/f'{task}.usda')
    stage=Usd.Stage.Open(str(path))
    for body in scene.bodies:
        prim=stage.GetPrimAtPath('/World/'+body.name)
        # Small fixture rotations must survive USD matrix extraction at the
        # evaluator's 1e-7 quaternion tolerance (float orient ops do not).
        q=UsdGeom.Xformable(prim).GetLocalTransformation().ExtractRotationQuat()
        actual=np.array([q.GetReal(),*q.GetImaginary()])
        assert min(np.max(np.abs(actual-body.q)),np.max(np.abs(actual+body.q)))<1e-7
        rigid=UsdPhysics.RigidBodyAPI(prim)
        if body.static:assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        else:
            assert bool(rigid.GetKinematicEnabledAttr().Get())==(body.name in scene.parameters['kinematic'])
            if body.name in scene.parameters['kinematic']:
                assert prim.GetAttribute('physxRigidBody:enableCCD').Get() is False
            assert UsdPhysics.MassAPI(prim).GetMassAttr().Get()==pytest.approx(body.mass_properties()[0],rel=1e-6)
        for i in range(len(body.parts)):
            child=stage.GetPrimAtPath(f'/World/{body.name}/shape_{i}')
            assert child.HasAPI(UsdPhysics.CollisionAPI)
        if body.name in ('cup','spoon'):
            wall=UsdGeom.Mesh.Get(stage,f'/World/{body.name}/rebuilt/part_0')
            points=np.asarray(wall.GetPointsAttr().Get())
            inner=body.parts[0].size[0]-.003
            # The new one-piece mesh also contains the floor, below the cavity.
            above_floor=points[points[:,2]>.008+1e-8]
            # Bound the finite polygon/subdivision chord error to 30 micrometres.
            assert np.min(np.linalg.norm(above_floor[:,:2],axis=1))>=inner-.00003
            assert not wall.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    for body in scene.bodies:
        if body.role=='projectile':
            surfaces=[UsdGeom.Mesh(p) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/'+body.name+'/rebuilt')) if p.IsA(UsdGeom.Mesh)]
            assert surfaces
            for surface in surfaces:
                assert not surface.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
                points=np.asarray(surface.GetPointsAttr().Get());radii=np.linalg.norm(points,axis=1)
                radius=body.parts[0].size[0]
                assert radii.min()>=radius*.990 and radii.max()<=radius+.00008
                assert len(surface.GetNormalsAttr().Get())==len(points)
    if 'bounce_threshold_m_s' in scene.parameters:
        assert stage.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:bounceThreshold').Get()==pytest.approx(scene.parameters['bounce_threshold_m_s'])
    for name,settings in scene.parameters.get('physics_materials',{}).items():
        material=UsdPhysics.MaterialAPI(stage.GetPrimAtPath('/World/'+name+'/Material'))
        if 'friction' in settings:
            assert material.GetDynamicFrictionAttr().Get()==pytest.approx(settings['friction'])
        if 'restitution' in settings:
            assert material.GetRestitutionAttr().Get()==pytest.approx(settings['restitution'])
    if task=='push':
        from pxr import Usd as UsdAPI
        target=stage.GetPrimAtPath('/World/moving_target')
        assert all(not p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.RigidBodyAPI)
                   for p in UsdAPI.PrimRange(target))
        transform=UsdGeom.Xformable(target).GetLocalTransformation()
        assert np.allclose(np.asarray(transform)[3,:2],target_position(scene,0))
        half_x,half_y=np.asarray(scene.parameters['target_size_xy_m'])/2
        for i,(axis,inner,outer) in enumerate(((1,-half_y,-half_y-.006),(1,half_y,half_y+.006),
                                              (0,-half_x,-half_x-.006),(0,half_x,half_x+.006))):
            edge=UsdGeom.Mesh(target.GetChild(f'edge_{i}'))
            positions=np.asarray(edge.GetPointsAttr().Get())[:,axis]
            assert np.allclose([positions.min(),positions.max()],sorted([inner,outer]))
            material,_=UsdShade.MaterialBindingAPI(edge.GetPrim()).ComputeBoundMaterial()
            assert str(material.GetPath())=='/World/Details/White'
    if task=='catch':
        for name in scene.parameters['transparent']:
            child=stage.GetPrimAtPath(f'/World/{name}/rebuilt/part_0')
            material,_=UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
            shader=UsdShade.Shader.Get(stage,str(material.GetPath())+'/Surface')
            assert shader.GetSourceAssetSubIdentifier('mdl')=='OmniGlass'
            assert shader.GetInput('thin_walled').Get() is False
        for name in scene.parameters['balls']:
            visual=stage.GetPrimAtPath(f'/World/{name}/rebuilt/part_0')
            material,_=UsdShade.MaterialBindingAPI(visual).ComputeBoundMaterial()
            shader=UsdShade.Shader.Get(stage,str(material.GetPath())+'/Surface')
            c=shader.GetInput('diffuse_color_constant').Get()
            if name in scene.parameters['green']:assert c[1]>c[0] and c[1]>c[2]
            else:assert c[0]>c[1] and c[0]>c[2]


def test_goalkeeper_kick_is_rotation_about_hip_with_direct_and_bank_aims():
    from agentbenchmark.dynamic_motion import kicking_quaternion
    direct=build('goalkeeper',0);bank=build('goalkeeper',1)
    for scene in (direct,bank):
        p=scene.parameters;body=scene.mapping()['launcher']
        first=motor_poses(scene,0)['launcher']
        last=motor_poses(scene,p['launch_duration_s'])['launcher']
        assert first[:3]==last[:3]==list(body.position)
        assert np.allclose(first[3:],body.q)
        assert np.allclose(last[3:],kicking_quaternion(p['launch_yaw_rad'],p['kick_end_rad']))
        foot=np.array(body.parts[1].center)
        shift=rotation(last[3:])@foot-rotation(first[3:])@foot
        assert np.dot(shift[:2],p['launch_direction_xy'])>.085
        assert 'launcher_player' in scene.mapping() and 'launcher_guide' not in scene.mapping()
        for t in np.linspace(0,p['launch_duration_s'],101):
            pose=motor_poses(scene,float(t))['launcher']
            assert corners(body,pose)[:,2].min()>.008
    assert abs(bank.parameters['launch_direction_xy'][0])>.6


def test_dynamic_public_rules_do_not_expose_seeded_private_parameters():
    from agentbenchmark.dynamic_protocol import public_task
    import json
    for task in NAMES:
        text=json.dumps(public_task(task,100))
        for private in ['release_interval_s','launch_direction_xy','target_phase_rad','motor_offsets_m','physics_materials']:
            assert private not in text
        assert 'pauses between requests' in public_task(task,100)['physics']


def test_start_budget_and_errors_do_not_reveal_grasp_truth():
    from agentbenchmark.dynamic_protocol import process_request
    from robotower.protocol import Episode
    episode=Episode(3);calls=[]
    def execute(request):
        calls.append(request);return {'executed':True}
    assert process_request('{"op":"start","held":true}',episode,execute,task='catch')=={'executed':False,'error':'invalid_request'}
    assert not calls and episode.used==1
    assert process_request('{"op":"start"}',episode,execute,task='catch')=={'executed':True}
    process_request('{"op":"submit","reason":"done"}',episode,execute,task='catch')
    assert episode.status=='submitted' and episode.used==3


def test_loaded_spoon_center_of_mass_has_supported_margin():
    scene=build('carry');b=scene.mapping()
    # Regression for the native v005 rest tipping under the long handle.
    masses=[];weighted=[]
    for name in ('spoon','ball_00'):
        mass,center,_=b[name].mass_properties()
        masses.append(mass);weighted.append(mass*(np.array(b[name].position)+center))
    center=sum(weighted)/sum(masses)
    rest=b['spoon_rest'];size=np.array(rest.parts[0].size)
    assert np.all(np.abs(center[:2]-np.array(rest.position[:2]))<size[:2]/2-.005)
