"""Compose exported task objects into the fixed native robot installation."""
from pathlib import Path


def mount_scene(stage, asset, scene, tabletop_z):
    from pxr import Gf, UsdGeom, UsdPhysics

    root = "/World/Tabletop"
    if stage.GetPrimAtPath(root):
        raise ValueError("Task scene already exists")
    parent = UsdGeom.Xform.Define(stage, root)
    parent.GetPrim().GetReferences().AddReference(str(Path(asset).resolve()), "/World")
    parent.AddTranslateOp().Set(Gf.Vec3d(0., 0., tabletop_z))
    # Keep exactly one real table and one physics scene from RoboDojo.
    stage.OverridePrim(root + "/table").SetActive(False)
    stage.OverridePrim(root + "/Physics").SetActive(False)
    for entry in scene.joints:
        joint = UsdPhysics.RevoluteJoint.Get(stage, root + "/" + entry["name"])
        joint.GetBody1Rel().SetTargets([root + "/" + entry["body"]])
        if 'parent' in entry:
            joint.GetBody0Rel().SetTargets([root+'/'+entry['parent']])
            continue
        anchor = list(entry["world_anchor"])
        anchor[2] += tabletop_z
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*anchor))
    return {body.name: root + "/" + body.name for body in scene.bodies if body.name != "table"}
