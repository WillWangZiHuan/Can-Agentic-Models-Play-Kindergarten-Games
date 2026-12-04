"""The voxel player's rigid visible boot shares the actual kicking body."""
import json
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdSkel
from agentbenchmark.appearance import ASSETS
from agentbenchmark.dynamic_scenes import build
from agentbenchmark.dynamic_assets import write_dynamic_scene
from agentbenchmark.dynamic_motion import motor_poses


def test_block_boot_geometry_matches_contact_envelope():
    scene=build('goalkeeper')
    for asset,body,index in [('football_kicking_leg','launcher',1),('football_player','launcher_player',3)]:
        with np.load(ASSETS/'models'/f'{asset}.npz',allow_pickle=False) as data:
            i=next(i for i,m in enumerate(json.loads(str(data['materials']))) if m['material']=='boot_leather')
            p=data[f'{i}_points'];boot=p[p[:,2]<-.0839]
            normals=data[f'{i}_normals']
        contact=scene.mapping()[body].parts[index]
        lower=np.array(contact.center)-np.array(contact.size)/2
        upper=np.array(contact.center)+np.array(contact.size)/2
        assert np.allclose(boot.min(0),lower,atol=1e-6)
        assert np.allclose(boot.max(0),upper,atol=1e-6)
        assert np.allclose(np.max(abs(normals),axis=1),1.,atol=1e-6)


def test_block_leg_is_a_child_of_the_physical_launcher(tmp_path):
    scene=build('goalkeeper');stage=Usd.Stage.Open(str(write_dynamic_scene(scene,tmp_path/'player.usda')))
    launcher=stage.GetPrimAtPath('/World/launcher')
    assert launcher.HasAPI(UsdPhysics.RigidBodyAPI)
    visual=stage.GetPrimAtPath('/World/launcher/rebuilt')
    meshes=[p for p in Usd.PrimRange(visual) if p.IsA(UsdGeom.Mesh)]
    assert meshes
    for mesh in meshes:
        assert not mesh.HasAPI(UsdPhysics.CollisionAPI)
        assert not mesh.HasAPI(UsdSkel.BindingAPI)
    # Applying each physical pose also carries every visible vertex. No second
    # animation clock or skin blend can move the boot away from its contact box.
    xform=UsdGeom.Xformable(launcher)
    xform.ClearXformOpOrder()
    from pxr import Gf
    move=xform.AddTranslateOp();rotate=xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    local=Gf.Vec3d(*map(float,np.array(UsdGeom.Mesh(meshes[0]).GetPointsAttr().Get())[0]))
    support=stage.GetPrimAtPath('/World/launcher_player/rebuilt')
    initial=UsdGeom.XformCache().GetLocalToWorldTransform(support)
    for t in np.linspace(0,.22,9):
        x,y,z,w,qx,qy,qz=motor_poses(scene,float(t))['launcher']
        move.Set(Gf.Vec3d(x,y,z));rotate.Set(Gf.Quatd(w,Gf.Vec3d(qx,qy,qz)))
        cache=UsdGeom.XformCache()
        expected=cache.GetLocalToWorldTransform(launcher).Transform(local)
        actual=cache.GetLocalToWorldTransform(meshes[0]).Transform(local)
        assert np.allclose(actual,expected,atol=1e-7)
        assert cache.GetLocalToWorldTransform(support)==initial
