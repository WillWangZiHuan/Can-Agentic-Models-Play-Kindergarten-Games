"""Real USD composition tests, without PhysX or robot dynamics."""
import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from agentbenchmark.export import write_scene
from agentbenchmark.native_scene import mount_scene
from agentbenchmark.scenes import build


@pytest.mark.parametrize("task", ["tower", "jenga", "cantilever", "rods", "rocker", "domino"])
def test_task_composition_preserves_geometry_and_moves_joint_anchor(task, tmp_path):
    scene = build(task)
    asset = tmp_path / "scene.usda"
    write_scene(scene, asset)
    exported=Usd.Stage.Open(str(asset))
    table_material=UsdPhysics.MaterialAPI.Get(exported,'/World/table/Material')
    assert table_material.GetStaticFrictionAttr().Get()==pytest.approx(.8)
    assert table_material.GetDynamicFrictionAttr().Get()==pytest.approx(.8)
    for prim in exported.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            assert prim.GetAttribute('physxCollision:contactOffset').Get()==pytest.approx(.0005)
            assert prim.GetAttribute('physxCollision:restOffset').Get()==0
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdPhysics.Scene.Define(stage, "/World/Physics")
    paths = mount_scene(stage, asset, scene, .765)
    assert not stage.GetPrimAtPath("/World/Tabletop/table").IsActive()
    assert not stage.GetPrimAtPath("/World/Tabletop/Physics").IsActive()
    assert stage.GetPrimAtPath("/World/Physics").IsActive()
    cache = UsdGeom.XformCache()
    for body in scene.bodies:
        if body.name == "table": continue
        prim = stage.GetPrimAtPath(paths[body.name])
        world = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
        np.testing.assert_allclose(world, np.asarray(body.position) + [0, 0, .765], atol=1e-7)
        for child in Usd.PrimRange(prim):
            for rel in child.GetRelationships():
                for target in rel.GetTargets():
                    assert stage.GetPrimAtPath(target), str(target)
    for entry in scene.joints:
        joint = UsdPhysics.RevoluteJoint.Get(stage, "/World/Tabletop/" + entry["name"])
        assert str(joint.GetBody1Rel().GetTargets()[0]) == paths[entry["body"]]
        np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), np.asarray(entry["world_anchor"]) + [0, 0, .765], atol=1e-7)
