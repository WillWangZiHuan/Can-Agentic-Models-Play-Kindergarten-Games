from pathlib import Path

import pytest
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from agentbenchmark.appearance import bind_table
from agentbenchmark.export import write_scene
from agentbenchmark.scenes import build


def test_wood_textures_resolve_and_surfaces_do_not_replace_contact_material(tmp_path):
    asset=tmp_path/'task.usda';write_scene(build('jenga'),asset);stage=Usd.Stage.Open(str(asset))
    name=next(b.name for b in build('jenga').bodies if b.role=='material')
    shape=stage.GetPrimAtPath(f'/World/{name}/shape_0')
    binding=UsdShade.MaterialBindingAPI(shape)
    visible=stage.GetPrimAtPath(f'/World/{name}/rebuilt/part_0')
    visual,_=UsdShade.MaterialBindingAPI(visible).ComputeBoundMaterial()
    physics,_=binding.ComputeBoundMaterial(materialPurpose='physics')
    assert visual.GetPath()!=physics.GetPath()
    assert physics.GetPrim().HasAPI(UsdPhysics.MaterialAPI)
    shader=UsdShade.Shader.Get(stage,str(visual.GetPath())+'/Surface')
    for name in ['diffuse_texture','normalmap_texture']:
        value=shader.GetInput(name).Get()
        assert not Path(value.path).is_absolute()
        assert (asset.parent/value.path).is_file()


def test_table_appearance_keeps_support_geometry_and_physics(tmp_path):
    asset=tmp_path/'task.usda';write_scene(build('tower'),asset);stage=Usd.Stage.Open(str(asset))
    prim=stage.GetPrimAtPath('/World/table/shape_0')
    before={a.GetName():a.Get() for a in prim.GetAttributes()}
    physics=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')[0].GetPath()
    bind_table(stage,prim)
    assert before=={a.GetName():a.Get() for a in prim.GetAttributes()}
    assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')[0].GetPath()==physics


def test_cantilever_target_requires_more_than_single_block_overhang(tmp_path):
    scene=build('cantilever')
    assert scene.parameters['target_overhang_m']>scene.parameters['block_size_m'][0]/2
    path=tmp_path/'task.usda';write_scene(scene,path);stage=Usd.Stage.Open(str(path))
    line=stage.GetPrimAtPath('/World/target_line')
    assert line and not line.HasAPI(UsdPhysics.CollisionAPI)
    points=UsdGeom.Mesh(line).GetPointsAttr().Get()
    assert sum(p[0] for p in points)/4==pytest.approx(scene.parameters['edge_x_m']+.12)


def test_aperture_edging_leaves_all_rod_axes_open(tmp_path):
    import numpy as np
    from agentbenchmark.geometry import rotation
    scene = build('rods')
    path = tmp_path/'rods.usda'
    write_scene(scene, path)
    stage = Usd.Stage.Open(str(path))
    triangles = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/wall_tube/rebuilt')):
        if not prim.IsA(UsdGeom.Mesh):continue
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        mesh=UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get())
        indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        triangles.append(points[indices])
    triangles = np.concatenate(triangles)
    # An infinite rod axis must never strike a cap or strip across either mouth.
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    for rod in (body for body in scene.bodies if body.role == 'rod'):
        origin = np.asarray(rod.position)-scene.mapping()['wall_tube'].position
        direction = rotation(rod.q)[:, 2]
        h = np.cross(direction, c-a)
        det = np.einsum('ij,ij->i', b-a, h)
        mask = abs(det) > 1e-12
        u = np.einsum('ij,ij->i', origin-a, h)[mask]/det[mask]
        q = np.cross(origin-a, b-a)
        v = (q@direction)[mask]/det[mask]
        assert not np.any((u >= 0) & (v >= 0) & (u+v <= 1))


@pytest.mark.parametrize('task',['tower','cantilever'])
def test_each_piece_has_its_own_stain_on_visible_wood(tmp_path,task):
    scene=build(task)
    path=tmp_path/'stock.usda'
    write_scene(scene,path)
    stage=Usd.Stage.Open(str(path))
    stains=[]
    for body in scene.bodies:
        if body.role!='material':continue
        mesh=stage.GetPrimAtPath('/World/'+body.name+'/rebuilt/part_0')
        mat=UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        shader=UsdShade.Shader.Get(stage,str(mat.GetPath())+'/Surface')
        assert shader.GetInput('diffuse_texture').Get()
        color=tuple(shader.GetInput('diffuse_tint').Get())
        assert color==pytest.approx(body.color)
        stains.append(color)
    assert len(set(stains))==len(stains)
