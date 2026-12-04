import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from agentbenchmark.geometry import Part,Body,rotation,box_gap,obbs
from agentbenchmark.scenes import build,NAMES,domino,ROOT
from agentbenchmark.export import write_scene,read_scene


def test_mass_and_inertia_independent_analytic_values():
    p=Part('box',(.16,.04,.02));m,I=p.mass_inertia(600)
    assert m==pytest.approx(.0768)
    np.testing.assert_allclose(np.diag(I),[.0000128,.0001664,.00017408])
    body=Body('pair',[Part('box',(.02,.02,.02),(-.05,0,0)),Part('box',(.02,.02,.02),(.05,0,0))],(0,0,0))
    mass,com,inertia=body.mass_properties()
    np.testing.assert_allclose(com,0)
    assert inertia[1,1]-inertia[0,0]==pytest.approx(mass*.05**2)


@pytest.mark.parametrize('task',list(NAMES))
def test_usd_roundtrip_rigid_count_mass_and_principal_axes(task,tmp_path):
    from pxr import Usd,UsdPhysics,UsdGeom,Gf
    scene=build(task);path=tmp_path/f'{task}.usda';write_scene(scene,path)
    stage=Usd.Stage.Open(str(path));assert UsdGeom.GetStageMetersPerUnit(stage)==1.
    assert str(UsdGeom.GetStageUpAxis(stage))=='Z'
    for b in scene.bodies:
        prim=stage.GetPrimAtPath('/World/'+b.name)
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)==(not b.static)
        if b.static:continue
        mass,com,I=b.mass_properties();api=UsdPhysics.MassAPI(prim)
        assert api.GetMassAttr().Get()==pytest.approx(mass)
        np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(),com,atol=1e-8)
        q=api.GetPrincipalAxesAttr().Get();R=rotation([q.GetReal(),*q.GetImaginary()])
        actual=R@np.diag(api.GetDiagonalInertiaAttr().Get())@R.T
        np.testing.assert_allclose(actual,I,atol=1e-8,rtol=1e-5)
    restored=read_scene(path.with_suffix('.json'))
    assert restored.to_dict()==json.loads(path.with_suffix('.json').read_text())


def test_rocker_is_passive_and_com_below_pivot(tmp_path):
    from pxr import Usd,UsdPhysics
    s=build('rocker');b=s.mapping()['deck'];_,com,_=b.mass_properties()
    assert com[2]<s.joints[0]['local_anchor'][2]
    p=tmp_path/'rocker.usda';write_scene(s,p)
    st=Usd.Stage.Open(str(p));j=st.GetPrimAtPath('/World/swing');drive=UsdPhysics.DriveAPI(j,'angular')
    assert drive.GetStiffnessAttr().Get()==0
    assert drive.GetTargetVelocityAttr().Get()==0
    assert drive.GetDampingAttr().Get()==pytest.approx(.002*np.pi/180)


def test_rocker_short_frame_joint_and_colored_supply(tmp_path):
    from pxr import Usd, UsdShade
    scene=build('rocker');deck=scene.mapping()['deck'];joint=scene.joints[0]
    np.testing.assert_allclose(np.asarray(deck.position)+joint['local_anchor'],joint['world_anchor'])
    # Removing the suspension arms must preserve an above-COM pivot and clear top.
    assert 0 < joint['local_anchor'][2]-deck.mass_properties()[1][2] < .06
    top=deck.position[2]+deck.parts[0].size[2]/2
    assert all(b.position[2]+b.parts[0].size[2]/2 <= top-deck.parts[0].size[2]+1e-9
               for b in scene.bodies if b.name.startswith('post_'))
    assert all(deck.position[2]+p.center[2]+p.size[2]/2 <= top for p in deck.parts)
    cargo=[b for b in scene.bodies if b.role=='material']
    assert len(cargo)==scene.parameters['cargo_count']==12
    assert len({b.color for b in cargo})==12
    assert sum(b.position[0]<0 for b in cargo)==sum(b.position[0]>0 for b in cargo)==6
    for i,a in enumerate(scene.bodies):
        for b in scene.bodies[i+1:]:
            assert min(box_gap(x,y) for x in obbs(a) for y in obbs(b)) >= -1e-8
    path=tmp_path/'rocker.usda';write_scene(scene,path);stage=Usd.Stage.Open(str(path))
    for b in cargo:
        material,_=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(f'/World/{b.name}/shape_0')).ComputeBoundMaterial()
        assert material.GetSurfaceOutput('mdl').HasConnectedSource()
        shader=UsdShade.Shader.Get(stage,str(material.GetPath())+'/Surface')
        np.testing.assert_allclose(shader.GetInput('diffuse_color_constant').Get(),b.color)


@pytest.mark.parametrize('breaks',[2,3])
def test_damaged_domino_keeps_all_tiles_at_breaks(breaks):
    s=domino(breaks=breaks);assert len(s.parameters['initially_fallen'])==breaks
    assert len([b for b in s.bodies if b.role=='material'])==20
    for n in s.parameters['initially_fallen']:
        b=s.mapping()[n];np.testing.assert_allclose(b.position[:2],s.parameters['intact_poses'][n][:2])
        assert not b.static and abs(rotation(b.q)[2,2])<1e-8
    for i,a in enumerate(s.bodies):
        for b in s.bodies[i+1:]:
            assert min(box_gap(x,y) for x in obbs(a) for y in obbs(b))>=-1e-7


def test_s_curve_tiles_face_next_tile_without_shortcut_or_overlap():
    scene=domino();poses=list(scene.parameters['intact_poses'].values())
    centers=np.asarray([p[:2] for p in poses])
    assert centers[:,1].min()<-.33 and centers[:,1].max()>-.07
    assert np.all(np.diff(centers[:,0])>0)
    for a,b in zip(poses,poses[1:]):
        local=rotation(a[3:]).T@(np.asarray(b[:3])-a[:3])
        # A 60 mm tile can reach the next tile, within its 30 mm width.
        assert .035<local[0]<.06 and abs(local[1])<.015
    # Non-neighbours remain beyond the reach of a single falling tile.
    assert min(np.linalg.norm(a-b) for i,a in enumerate(centers)
               for b in centers[i+2:])>.06


def test_fixed_board_but_all_cantilever_blocks_are_free():
    s=build('cantilever');assert s.mapping()['start_board'].static
    woods=[b for b in s.bodies if b.role=='material']
    assert len(woods)==10 and all(not b.static for b in woods)
    assert all(tuple(b.parts[0].size)==(.16,.04,.02) for b in woods)


def test_rod_wall_has_open_holes_not_solid_convex_hull():
    s=build('rods')
    from agentbenchmark.geometry import Part
    wall=s.mapping()['wall_tube'];wall_boxes=obbs(wall)
    center=np.asarray(s.parameters['container_center_xy_m'])
    radius=(s.parameters['container_inner_radius_m']+s.parameters['container_outer_radius_m'])/2
    for rod in (b for b in s.bodies if b.role=='rod'):
        axis=rotation(rod.q)[:2,2]
        offset=np.asarray(rod.position[:2])-center
        along=math.sqrt(radius**2-float(offset@offset))
        for sign in (-1,1):
            xy=np.asarray(rod.position[:2])+sign*along*axis
            probe=Body('probe',[Part('box',(.001,.001,.001))],(*xy,rod.position[2]))
            assert all(box_gap(obbs(probe)[0],w)>0 for w in wall_boxes)


def test_native_entry_does_not_launch_by_default(tmp_path):
    from agentbenchmark.export import write_scene
    asset = tmp_path / "cantilever.usda"
    write_scene(build("cantilever"), asset)
    r=subprocess.run([sys.executable,str(ROOT/'scripts/native_scene_smoke.py'),'--scene',
                       str(asset)],capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    assert result['native_physics_started'] is False
    assert result['native_task_accepted'] is False


def test_sphere_geometry_does_not_change_when_it_spins():
    from agentbenchmark.geometry import corners,quat
    ball=Body('ball',[Part('sphere',(.016,))],(.02,-.12,.16))
    np.testing.assert_allclose(corners(ball),corners(ball,[*ball.position,*quat((1,2,3),1.2)]))
    moved=corners(ball,[.024,-.12,.16,*quat((1,2,3),1.2)])
    assert np.linalg.norm(moved-corners(ball),axis=1).max()==pytest.approx(.004)
