"""OpenUSD authoring only. Does not run PhysX or claim native compatibility."""
import json
from pathlib import Path
import numpy as np
from .geometry import Scene, rotation
from .appearance import bind_part, pbr, VERSION


def write_scene(scene: Scene, target):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(target))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.GetRootLayer().customLayerData = {'status':'development_unvalidated', 'task':scene.task,
        'frame':'tabletop_relative_z_up', 'world_tabletop_z_m':.765,
        'evidence':'USD schema export; not physics validation', 'appearance_version':VERSION}
    physics = UsdPhysics.Scene.Define(stage, '/World/Physics')
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    physics.CreateGravityMagnitudeAttr(9.81)
    if scene.task == 'cantilever':
        x = scene.parameters['edge_x_m']+scene.parameters['target_overhang_m']
        target_line = UsdGeom.Mesh.Define(stage, '/World/target_line')
        target_line.CreatePointsAttr([(x-.0015,-.24,.0003),(x+.0015,-.24,.0003),
                                     (x+.0015,-.08,.0003),(x-.0015,-.08,.0003)])
        target_line.CreateFaceVertexCountsAttr([4]); target_line.CreateFaceVertexIndicesAttr([0,1,2,3])
        target_line.CreateDoubleSidedAttr(True); target_line.CreateSubdivisionSchemeAttr('none')
        marker = pbr(stage, '/World/TargetMark', (.62,.38,.08), roughness=.85)
        UsdShade.MaterialBindingAPI.Apply(target_line.GetPrim()).Bind(marker)
    if scene.task == 'tower':
        # A painted boundary only: no raised rail, collision or support surface.
        lo, hi = scene.parameters['build_zone']['xy_bounds_m']
        x0, y0 = lo; x1, y1 = hi; width = .003
        rectangles = [(x0-width, y0-width, x1+width, y0),
                      (x0-width, y1, x1+width, y1+width),
                      (x0-width, y0, x0, y1), (x1, y0, x1+width, y1)]
        for i, (left, bottom, right, top) in enumerate(rectangles):
            mark = UsdGeom.Mesh.Define(stage, f'/World/build_zone/edge_{i}')
            mark.CreatePointsAttr([(left,bottom,.0003), (right,bottom,.0003),
                                   (right,top,.0003), (left,top,.0003)])
            mark.CreateFaceVertexCountsAttr([4]); mark.CreateFaceVertexIndicesAttr([0,1,2,3])
            mark.CreateDoubleSidedAttr(True); mark.CreateSubdivisionSchemeAttr('none')
            mark.CreateDisplayColorAttr([Gf.Vec3f(.12,.48,.72)])
    for b in scene.bodies:
        root = UsdGeom.Xform.Define(stage, '/World/'+b.name)
        root.AddTranslateOp().Set(Gf.Vec3d(*b.position))
        root.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(b.q[0],Gf.Vec3d(*b.q[1:])))
        prim = root.GetPrim()
        prim.SetCustomDataByKey('role', b.role)
        if not b.static:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass, com, inertia = b.mass_properties()
            m = UsdPhysics.MassAPI.Apply(prim)
            m.CreateMassAttr(mass); m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
            values, axes = np.linalg.eigh(inertia)
            if scene.task in ('pedestal','bins'):
                # Align principal axes with the link basis before float32 PhysX
                # readback. Eigenvectors are unordered for the USD MassAPI.
                from itertools import permutations
                order=max(permutations(range(3)),key=lambda perm:sum(abs(axes[i,k]) for i,k in enumerate(perm)))
                axes,values=axes[:,order],values[list(order)]
                axes*=np.where(np.diag(axes)<0,-1.,1.)
            if np.linalg.det(axes)<0: axes[:,0]*=-1
            # Gf uses row-vector matrices, whereas analytic tensors use columns.
            q = Gf.Matrix3d(*axes.T.flatten().tolist()).ExtractRotation().GetQuat()
            m.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
            m.CreatePrincipalAxesAttr(Gf.Quatf(q.GetReal(),Gf.Vec3f(q.GetImaginary())))
        material = UsdShade.Material.Define(stage, '/World/'+b.name+'/Material')
        m = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        m.CreateStaticFrictionAttr(b.friction)
        m.CreateDynamicFrictionAttr(b.friction if b.name=='table' else .75*b.friction)
        m.CreateRestitutionAttr(0.)
        for i,p in enumerate(b.parts):
            path = '/World/'+b.name+f'/shape_{i}'
            if p.kind == 'box':
                g = UsdGeom.Cube.Define(stage,path); g.CreateSizeAttr(1.)
            elif p.kind == 'sphere':
                g = UsdGeom.Sphere.Define(stage,path); g.CreateRadiusAttr(p.size[0])
            else:
                g = UsdGeom.Cylinder.Define(stage,path)
                g.CreateRadiusAttr(p.size[0]); g.CreateHeightAttr(p.size[1]); g.CreateAxisAttr('Z')
            g.AddTranslateOp().Set(Gf.Vec3d(*p.center))
            g.AddOrientOp().Set(Gf.Quatf(p.q[0],Gf.Vec3f(*p.q[1:])))
            if p.kind == 'box': g.AddScaleOp().Set(Gf.Vec3d(*p.size))
            g.CreateDisplayColorAttr([Gf.Vec3f(*b.color)])
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            # Match RoboTower's explicit contact shell; engine defaults are too
            # large for the thin plates, domino gaps and rod apertures here.
            g.GetPrim().AddAppliedSchema('PhysxCollisionAPI')
            g.GetPrim().CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0005)
            g.GetPrim().CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material, materialPurpose='physics')
            bind_part(stage,g,scene,b,i)
        # PhysX options are authored by name, with no requirement to import Isaac on CPU.
        if not b.static:
            prim.AddAppliedSchema('PhysxRigidBodyAPI')
            if scene.task=='rollers' and b.name.startswith('roller_'):
                prim.CreateAttribute('physxRigidBody:angularDamping',Sdf.ValueTypeNames.Float).Set(.85)
                prim.CreateAttribute('physxRigidBody:linearDamping',Sdf.ValueTypeNames.Float).Set(.65)
            prim.CreateAttribute('physxRigidBody:enableCCD',Sdf.ValueTypeNames.Bool).Set(True)
            if scene.task=='rods' and b.role=='rod':
                # A blocked rod should separate without a high-speed launch when
                # a finger or a tube aperture releases stored penetration.
                prim.CreateAttribute('physxRigidBody:maxDepenetrationVelocity',Sdf.ValueTypeNames.Float).Set(.5)
            position_iterations=32 if scene.task=='rods' and b.role=='rod' else 16
            prim.CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(position_iterations)
            prim.CreateAttribute('physxRigidBody:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(4)
    for entry in scene.joints:
        j = UsdPhysics.RevoluteJoint.Define(stage, '/World/'+entry['name'])
        j.CreateBody1Rel().SetTargets(['/World/'+entry['body']])
        j.CreateAxisAttr(entry['axis'])
        if 'parent' in entry:
            j.CreateBody0Rel().SetTargets(['/World/'+entry['parent']])
            j.CreateLocalPos0Attr(Gf.Vec3f(*entry['parent_anchor']))
            # Explicit frames keep PhysX from treating the already folded pose as angle zero.
            orientation=entry['frame_q']
            frame=Gf.Quatf(orientation[0],Gf.Vec3f(*orientation[1:]))
            j.CreateLocalRot0Attr(frame)
            j.CreateLocalRot1Attr(frame)
            j.CreateLowerLimitAttr(entry['limits_deg'][0])
            j.CreateUpperLimitAttr(entry['limits_deg'][1])
        else:j.CreateLocalPos0Attr(Gf.Vec3f(*entry['world_anchor']))
        j.CreateLocalPos1Attr(Gf.Vec3f(*entry['local_anchor']))
        # The crease has an elastic rest angle; free pivots use only passive damping.
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular')
        drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(entry.get('spring_Nm_per_rad',0.) * np.pi / 180)
        if 'rest_deg' in entry:drive.CreateTargetPositionAttr(entry['rest_deg'])
        # USD angular velocity is degrees/s; convert torque/(rad/s) to torque/(deg/s).
        drive.CreateDampingAttr(scene.parameters['passive_damping_Nms_per_rad'] * np.pi / 180)
        drive.CreateTargetVelocityAttr(0.)
    from .challenge_scenes import NAMES as CHALLENGES
    if scene.task in CHALLENGES:
        from .challenge_assets import decorate
        decorate(stage,scene)
    if scene.task in ('tower','jenga','cantilever','rods','rocker','domino'):
        from .asset_detail import refine
        refine(stage,scene)
    from .studio import bench_surface
    bench_surface(stage)
    stage.GetRootLayer().Save()
    target.with_suffix('.json').write_text(json.dumps(scene.to_dict(),ensure_ascii=False,indent=2)+'\n')


def read_scene(path):
    from .geometry import Body, Part
    data = json.loads(Path(path).read_text())
    bodies = [Body(**{**b,'parts':[Part(**p) for p in b['parts']]}) for b in data['bodies']]
    return Scene(data['task'],data['name'],bodies,data['parameters'],data['joints'])
