"""Physical/visual boundaries for the detailed product shells."""
import numpy as np
import pytest
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf
from agentbenchmark.dynamic_registry import NAMES,build,DYNAMIC_NAMES,HOUSEHOLD_NAMES
from agentbenchmark.export import write_scene
from agentbenchmark.dynamic_assets import write_dynamic_scene
from agentbenchmark.household_assets import write_household_scene


@pytest.mark.parametrize('task',NAMES)
def test_detailed_shells_keep_exact_colliders_and_resolved_assets(task,tmp_path):
    scene=build(task);path=tmp_path/f'{task}.usda'
    writer=write_household_scene if task in HOUSEHOLD_NAMES else write_dynamic_scene if task in DYNAMIC_NAMES else write_scene
    writer(scene,path);stage=Usd.Stage.Open(str(path))
    colliders=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    disabled={str(p.GetPath()) for p in colliders if not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()}
    sheets = {f'/World/{name}/sheet_collider' for name in scene.parameters.get('paper_facets', {})}
    debris = {f'/World/{name}/shape_0' for name in scene.parameters.get('debris_visual_hulls', ())}
    assert disabled == debris | sheets
    assert len(colliders)-len(disabled)==sum(len(b.parts) for b in scene.bodies)
    for body in scene.bodies:
        prim=stage.GetPrimAtPath('/World/'+body.name)
        visual=stage.GetPrimAtPath('/World/'+body.name+'/rebuilt')
        assert visual and any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(visual))
        for child in prim.GetChildren():
            if child.HasAPI(UsdPhysics.CollisionAPI):
                assert UsdGeom.Imageable(child).GetVisibilityAttr().Get()=='invisible'
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)==(not body.static)
        if not body.static:assert UsdPhysics.MassAPI(prim).GetMassAttr().Get()==pytest.approx(body.mass_properties()[0],rel=1e-6)
    hulls={f'/World/{name}/rebuilt/part_0' for name in scene.parameters.get('debris_visual_hulls',())}
    hulls.update(sheets)
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get());indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            assert points.ndim==2 and np.isfinite(points).all()
            assert indices.min()>=0 and indices.max()<len(points)
            assert prim.HasAPI(UsdPhysics.CollisionAPI)==(str(prim.GetPath()) in hulls)
            if str(prim.GetPath()) in hulls:
                assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()=='convexHull'
            uv=UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
            if uv:assert len(uv.Get())==len(points) and np.isfinite(uv.Get()).all()
            normals=mesh.GetNormalsAttr().Get()
            if normals:assert np.isfinite(normals).all()
        for attr in prim.GetAttributes():
            if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
                a=attr.Get()
                if a and a.path.endswith(('.png','.jpg')):assert a.resolvedPath


@pytest.mark.parametrize('task,name',[('tower','ell_0'),('tower','tee_0'),('train','load_cargo_02')])
def test_joined_mesh_caps_do_not_bridge_the_notches(task,name,tmp_path):
    scene=build(task);path=tmp_path/'shape.usda'
    (write_dynamic_scene if task=='train' else write_scene)(scene,path)
    stage=Usd.Stage.Open(str(path));mesh=UsdGeom.Mesh.Get(stage,f'/World/{name}/rebuilt/part_0')
    p=np.array(mesh.GetPointsAttr().Get());index=list(mesh.GetFaceVertexIndicesAttr().Get());offset=0;checked=0
    parts=scene.mapping()[name].parts
    for count in mesh.GetFaceVertexCountsAttr().Get():
        f=p[index[offset:offset+count]];offset+=count
        if count==3 and np.ptp(f[:,2])<1e-8:
            center=f.mean(0);checked+=1
            assert any(np.all(np.abs(center[:2]-np.array(part.center[:2]))<=np.array(part.size[:2])/2+.0002) for part in parts)
    assert checked>0


def test_cloth_top_texture_has_two_dimensional_area(tmp_path):
    path=tmp_path/'wipe.usda';write_household_scene(build('wipe'),path)
    stage=Usd.Stage.Open(str(path));mesh=UsdGeom.Mesh.Get(stage,'/World/cloth/rebuilt/part_0')
    points=np.asarray(mesh.GetPointsAttr().Get());uv=np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get())
    top=points[:,2]>np.quantile(points[:,2],.9)
    # A collapsed cap UV previously rendered radial rings instead of woven cloth.
    assert np.linalg.matrix_rank(uv[top]-uv[top].mean(0))==2
    assert np.ptp(uv[top],axis=0).min()>.2


def test_roller_wood_grain_follows_the_axis_and_caps(tmp_path):
    path=tmp_path/'rollers.usda'
    write_scene(build('rollers'),path)
    stage=Usd.Stage.Open(str(path))
    for i in range(3):
        root=stage.GetPrimAtPath(f'/World/roller_{i}/rebuilt')
        textures=set()
        for prim in root.GetChildren():
            mesh=UsdGeom.Mesh(prim)
            material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            shader=UsdShade.Shader.Get(stage,str(material.GetPath())+'/Surface')
            assert shader.GetInput('metallic_constant').Get()==0
            texture=shader.GetInput('diffuse_texture').Get().path.split('/')[-1]
            textures.add(texture)
            points=np.asarray(mesh.GetPointsAttr().Get())
            uv=np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get())
            if texture=='white_oak_veneer_diff.jpg':
                assert np.corrcoef(points[:,2],uv[:,1])[0,1]>.999
            else:
                assert np.allclose(np.abs(points[:,2]),.075)
                assert uv.min()>=0 and uv.max()<=1
        assert textures=={'white_oak_veneer_diff.jpg','timber_endgrain.png'}


def test_rod_grips_do_not_sample_neighboring_atlas_materials(tmp_path):
    path=tmp_path/'rods.usda';scene=build('rods');write_scene(scene,path)
    stage=Usd.Stage.Open(str(path))
    for body in scene.bodies:
        if body.role!='rod':continue
        grip=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/'+body.name+'/rebuilt')):
            if not prim.IsA(UsdGeom.Mesh):continue
            material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if 'rubber_grip' in str(material.GetPath()):grip.append(material)
        assert grip
        for material in grip:
            shader=UsdShade.Shader.Get(stage,str(material.GetPath())+'/Surface')
            assert not shader.GetInput('diffuse_texture')
            assert shader.GetInput('metallic_constant').Get()==0
            assert shader.GetInput('reflection_roughness_constant').Get()>.7


def test_football_panels_have_consistent_outward_faces():
    import json
    from agentbenchmark.appearance import ASSETS
    catalog=json.loads((ASSETS/'models/small_catalog.json').read_text())
    asset=ASSETS/'models'/(catalog['goalkeeper']['ball_00']+'.npz')
    with np.load(asset,allow_pickle=False) as data:
        checked=0
        for i,material in enumerate(json.loads(str(data['materials']))):
            if 'leather' not in material['material']:continue
            triangles=data[f'{i}_points'][data[f'{i}_triangles']]
            normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            # Opposite winding in the radial bands caused a false pit in the
            # center of every panel, even though all vertices lay on the ball.
            assert np.all(np.sum(normal*triangles.mean(axis=1),axis=1)>0)
            checked+=len(triangles)
        assert checked>0


@pytest.mark.parametrize('asset,material,y0,y1,zcenter',[
    ('dustpan','petrol_molded_plastic',.08,.14,.034),
    ('teaspoon','brushed_stainless',-.05,-.01,.0035),
])
def test_tool_grip_normals_point_away_from_the_shaft(asset,material,y0,y1,zcenter):
    import json
    from agentbenchmark.appearance import ASSETS
    with np.load(ASSETS/'models'/(asset+'.npz'),allow_pickle=False) as data:
        i=next(i for i,m in enumerate(json.loads(str(data['materials']))) if m['material']==material)
        p=data[f'{i}_points'];normal=data[f'{i}_normals']
    mask=(p[:,1]>y0)&(p[:,1]<y1)
    # The dustpan's narrow raised thumb ribs share its plastic material but
    # have their own local radial axes. Inspect the exposed shaft flanks.
    if asset=='dustpan':mask &= np.abs(p[:,0])>.008
    radial=p[mask].copy();radial[:,1]=0;radial[:,2]-=zcenter
    assert len(radial)>100
    assert np.mean(np.sum(radial*normal[mask],axis=1)>0)>.99
