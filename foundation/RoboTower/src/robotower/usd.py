"""USD authoring; import only after Isaac Sim starts."""
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
import numpy as np
from transforms3d.quaternions import mat2quat
from robotower.materials import mass_properties


def body(stage, path, boxes, position, color=(.2,.6,.8), mass=.08,
         static=False, friction=.6, contact_offset=.0005):
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*position))
    root.AddOrientOp().Set(Gf.Quatf(1))
    prim = root.GetPrim()
    if not static:
        UsdPhysics.RigidBodyAPI.Apply(prim)
        properties=UsdPhysics.MassAPI.Apply(prim)
        properties.CreateMassAttr(mass)
        com,inertia=mass_properties(boxes,mass)
        values,axes=np.linalg.eigh(inertia)
        if np.linalg.det(axes)<0:axes[:,0]*=-1
        q=mat2quat(axes)
        properties.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        properties.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
        properties.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]),Gf.Vec3f(*q[1:])))
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rigid.CreateSolverPositionIterationCountAttr(16)
        rigid.CreateSolverVelocityIterationCountAttr(4)
        rigid.CreateEnableCCDAttr(True)
    mat = UsdShade.Material.Define(stage, path+'/physics')
    m = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    m.CreateStaticFrictionAttr(friction)
    m.CreateDynamicFrictionAttr(friction*.75)
    m.CreateRestitutionAttr(0)
    for i,b in enumerate(boxes):
        cube = UsdGeom.Cube.Define(stage, path+f'/box_{i}')
        cube.CreateSizeAttr(1)
        cube.AddTranslateOp().Set(Gf.Vec3d(*b.center))
        cube.AddScaleOp().Set(Gf.Vec3d(*b.size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        c=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        c.CreateContactOffsetAttr(contact_offset)
        c.CreateRestOffsetAttr(0)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, materialPurpose='physics')
    return prim
