"""V2 regression cases for the requested apparatus and scoring changes."""
import math
import numpy as np
import pytest
from agentbenchmark.dynamic_scenes import build, stadium
from agentbenchmark.dynamic_motion import motor_poses
from agentbenchmark.geometry import obbs, box_gap, corners


def test_seven_physical_balls_have_reproducible_variable_order():
    sequences=set()
    for seed in range(24):
        scene=build('catch',seed);p=scene.parameters
        assert len(p['balls'])==len(p['kinematic'])==7
        assert len(p['green'])==4
        sequences.add(tuple(p['green']))
        assert scene.to_dict()==build('catch',seed).to_dict()
        assert not any(b.name.startswith('slide_drive_') for b in scene.bodies)
        for name in p['balls']:
            b=scene.mapping()[name]
            assert not b.static and name not in p['kinematic']
    assert len(sequences)>12


def test_long_wagons_do_not_overlap_each_other_during_a_lap():
    scene=build('train');p=scene.parameters;b=scene.mapping()
    perimeter=4*p['half_straight_m']+2*math.pi*p['radius_m']
    for t in np.linspace(0,perimeter/p['speed_m_s'],240):
        poses=motor_poses(scene,float(t))
        for a,c in [('locomotive','wagon_load'),('wagon_load','wagon_unload')]:
            assert min(box_gap(x,y) for x in obbs(b[a],poses[a]) for y in obbs(b[c],poses[c]))>.002


def test_each_train_direction_has_three_different_physical_grasps():
    scene=build('train');p=scene.parameters;b=scene.mapping()
    assert len(p['load_cargo'])==len(p['unload_cargo'])==3
    assert set(p['load_cargo']).isdisjoint(p['unload_cargo'])
    for group in ('load_cargo','unload_cargo'):
        shapes=[[(part.kind,part.size) for part in b[n].parts] for n in p[group]]
        assert shapes[0]!=shapes[1]!=shapes[2]
        heights=[np.ptp(corners(b[n])[:,2]) for n in p[group]]
        assert sorted(heights)==pytest.approx([.016,.032,.040])
    assert b['wagon_load'].parts[0].size[0]==.22


def test_curling_base_has_clear_lane_and_three_trials():
    scene=build('curling')
    assert 'bumper' not in scene.mapping()
    assert len(scene.parameters['pucks'])==3
    assert {'rail_0','rail_2'}<=scene.mapping().keys()


def test_football_panels_are_visual_only_and_kick_uses_physical_boot(tmp_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    from agentbenchmark.dynamic_assets import write_dynamic_scene
    scene=build('goalkeeper');stage=Usd.Stage.Open(str(write_dynamic_scene(scene,tmp_path/'football.usda')))
    goal_y=scene.parameters['goal_y_m']
    line=UsdGeom.Mesh(stage.GetPrimAtPath('/World/markings/goalline'))
    assert np.mean(np.array(line.GetPointsAttr().Get())[:,1])==pytest.approx(goal_y)
    bodies=scene.mapping()
    assert bodies['crossbar'].position[1]<goal_y-.1
    assert bodies['goalpost_0'].position[1]==goal_y
    from pxr import UsdShade
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    panels={}
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/ball_00/rebuilt')):
        if not prim.IsA(UsdGeom.Mesh):continue
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        name=str(material.GetPath())
        points=np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        indices=np.array(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        edges=indices[:,[0,1,1,2,2,0]].reshape(-1,2)
        graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(points),len(points)))
        if name.endswith('black_leather') or name.endswith('ivory_leather'):
            panels[name.rsplit('/',1)[-1]]=connected_components(graph,directed=False,return_labels=False)
        radius=scene.parameters['ball_radius_m']
        assert np.linalg.norm(points,axis=1).min()>=radius*.990
        assert np.linalg.norm(points,axis=1).max()<=radius+.00008
    assert panels=={'football_black_leather':12,'football_ivory_leather':20}
    assert stage.GetPrimAtPath('/World/ball_00/shape_0').HasAPI(UsdPhysics.CollisionAPI)
    assert stage.GetPrimAtPath('/World/launcher/shape_1').HasAPI(UsdPhysics.CollisionAPI)


def test_ball_is_never_a_motor_target():
    for seed in [0,1,2,3]:
        scene=build('goalkeeper',seed)
        for t in np.linspace(0,.5,21):
            assert set(motor_poses(scene,float(t)))=={'launcher'}


def test_ronaldo_kit_has_readable_uv_assets_and_no_physics_changes(tmp_path):
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade
    from pathlib import Path
    from PIL import Image
    from agentbenchmark.dynamic_assets import write_dynamic_scene
    scene=build('goalkeeper')
    assert scene.parameters['player_kit']=={'club':'Manchester United','era':'2007-08','name':'RONALDO','number':7}
    path=write_dynamic_scene(scene,tmp_path/'ronaldo.usda');stage=Usd.Stage.Open(str(path))
    for side in ('front','back'):
        material_path='/World/RebuiltLooks/manutd_'+side
        patches=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/launcher_player/rebuilt')):
            if not prim.IsA(UsdGeom.Mesh):continue
            material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if str(material.GetPath())==material_path:patches.append(prim)
        assert len(patches)==1
        patch=patches[0];assert not patch.HasAPI(UsdPhysics.CollisionAPI)
        uv=np.array(UsdGeom.PrimvarsAPI(patch).GetPrimvar('st').Get())
        points=np.array(UsdGeom.Mesh(patch).GetPointsAttr().Get())
        assert uv.shape==(len(points),2) and np.isfinite(uv).all()
        assert np.ptp(uv,axis=0).min()>.8
        assert np.corrcoef(points[:,2],uv[:,1])[0,1]>.999
        horizontal=np.corrcoef(points[:,0],uv[:,0])[0,1]
        assert horizontal>.95 if side=='front' else horizontal<-.95
        shader=UsdShade.Shader.Get(stage,material_path+'/Surface')
        asset=shader.GetInput('diffuse_texture').Get()
        texture=Path(path).parent/asset.path
        assert texture.is_file() and Image.open(texture).size==(1024,1200)
        assert shader.GetInput('project_uvw').Get() is False
    assert scene.parameters['kinematic']==['launcher']


def test_train_table_pick_and_drop_areas_clear_the_complete_moving_envelope():
    scene=build('train');p=scene.parameters;b=scene.mapping()
    perimeter=4*p['half_straight_m']+2*math.pi*p['radius_m']
    stationary=[b[n] for n in p['load_cargo']]+[b['unload_station']]
    for t in np.linspace(0,perimeter/p['speed_m_s'],240):
        poses=motor_poses(scene,float(t))
        for name in p['kinematic']:
            moving=obbs(b[name],poses[name])
            for item in stationary:
                assert min(box_gap(a,c) for a in moving for c in obbs(item))>.002


@pytest.mark.parametrize("cargo,offset", [("load_cargo_01",0.),("load_cargo_02",.014)])
def test_low_pickup_has_room_for_open_fingers_and_wrist_camera(cargo,offset):
    # Native r008 exposed a permanently blocked jaw at the receiving tray.
    # Use robot envelopes rather than only the smaller cargo footprint.
    import json
    from pathlib import Path
    hand=json.loads((Path(__file__).parent/'data/train_open_hand.json').read_text())
    scene=build('train');p=scene.parameters;b=scene.mapping()
    tcp=np.array(b[cargo].position)+[0,0,offset]
    boxes=[(tcp+(np.array(lo)+hi)/2,np.eye(3),(np.array(hi)-lo)/2)
           for lo,hi in hand['boxes'].values()]
    for grasp_box in boxes:
        assert min(box_gap(grasp_box,x) for x in obbs(b['unload_station']))>.005
    perimeter=4*p['half_straight_m']+2*math.pi*p['radius_m']
    for t in np.linspace(0,perimeter/p['speed_m_s'],240):
        for name,pose in motor_poses(scene,float(t)).items():
            assert min(box_gap(a,c) for a in boxes for c in obbs(b[name],pose))>.005
