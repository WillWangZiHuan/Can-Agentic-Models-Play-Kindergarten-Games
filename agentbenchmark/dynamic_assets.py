"""Dynamic fixture physics, authored product assets and scoring-area markings."""
from pathlib import Path
import math
import numpy as np
from .export import write_scene
from .appearance import pbr


def push_target_outline(scene):
    """Four 6 mm paint strips outside the clear scoring opening, in target coordinates."""
    size_x,size_y=scene.parameters['target_size_xy_m']
    half_x,half_y=size_x/2,size_y/2
    outer_x,outer_y=half_x+.006,half_y+.006
    return ((-outer_x,-outer_y,outer_x,-half_y),(-outer_x,half_y,outer_x,outer_y),
            (-outer_x,-half_y,-half_x,half_y),(half_x,-half_y,outer_x,half_y))


def write_dynamic_scene(scene,target):
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics
    from .household_meshes import Surfaces
    write_scene(scene,target)
    stage=Usd.Stage.Open(str(target));surfaces=Surfaces(stage)
    if 'bounce_threshold_m_s' in scene.parameters:
        physics_scene=stage.GetPrimAtPath('/World/Physics')
        physics_scene.AddAppliedSchema('PhysxSceneAPI')
        physics_scene.CreateAttribute('physxScene:bounceThreshold',Sdf.ValueTypeNames.Float).Set(scene.parameters['bounce_threshold_m_s'])
    dark=pbr(stage,'/World/Details/Dark',(.035,.045,.055),roughness=.5)
    white=pbr(stage,'/World/Details/White',(.89,.89,.83),roughness=.7)
    def flat_rect(path,x0,y0,x1,y1,z,material):
        return surfaces.mesh(path,[(x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z)],[[0,1,2,3]],material)
    def annulus(path,xy,radius,width,z,material):
        vertices=[(xy[0]+r*math.cos(a),xy[1]+r*math.sin(a),z)
            for a in np.arange(96)*2*math.pi/96 for r in (radius-width/2,radius+width/2)]
        return surfaces.mesh(path,vertices,[[2*i,2*((i+1)%96),2*((i+1)%96)+1,2*i+1] for i in range(96)],material)
    for body in scene.bodies:
        prim=stage.GetPrimAtPath('/World/'+body.name)
        if body.name in scene.parameters.get('kinematic',[]):
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
            prim.GetAttribute('physxRigidBody:enableCCD').Set(False)
        physics=UsdPhysics.MaterialAPI(stage.GetPrimAtPath('/World/'+body.name+'/Material'))
        overrides=scene.parameters.get('physics_materials',{}).get(body.name,{})
        if 'friction' in overrides:
            physics.CreateStaticFrictionAttr(overrides['friction'])
            physics.CreateDynamicFrictionAttr(overrides['friction'])
        if 'restitution' in overrides:
            physics.CreateRestitutionAttr(overrides['restitution'])
        # Explicit combine modes make authored surface parameters reproducible.
        pp=physics.GetPrim();pp.AddAppliedSchema('PhysxMaterialAPI')
        pp.CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token).Set('average')
        pp.CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set('max')
        if body.role=='projectile':
            prim.CreateAttribute('physxRigidBody:angularDamping',Sdf.ValueTypeNames.Float).Set(.02)
    if scene.task=='goalkeeper':
        flat_rect('/World/markings/center',-.36,-.036,.36,-.032,.0082,white)
        goal_y=scene.parameters['goal_y_m']
        flat_rect('/World/markings/goalline',-.36,goal_y-.0015,.36,goal_y+.0015,.0082,white)
        annulus('/World/markings/center_circle',(0,-.034),.075,.002,.0082,white)
    if scene.task=='curling':
        blue=pbr(stage,'/World/Details/Blue',(.055,.25,.54),roughness=.7)
        red=pbr(stage,'/World/Details/Red',(.72,.08,.08),roughness=.7)
        for i,r in enumerate(scene.parameters['target_radii_m']):
            annulus(f'/World/markings/ring_{i}',scene.parameters['target_center_xy_m'],r,.003,.0082,[red,dark,blue][i])
        flat_rect('/World/markings/start',-.39,-.27,.39,-.267,.0082,blue)
        flat_rect('/World/markings/release',-.39,-.13,.39,-.127,.0082,red)
    if scene.task=='carry':
        x,y=scene.parameters['finish_center_xy_m'];w=.002
        for i,(x0,y0,x1,y1) in enumerate([(x-.059,y-.059,x+.059,y-.057),(x-.059,y+.057,x+.059,y+.059),
                                         (x-.059,y-.057,x-.057,y+.057),(x+.057,y-.057,x+.059,y+.057)]):
            flat_rect(f'/World/markings/arrival_{i}',x0,y0,x1,y1,.0062,dark)
    if scene.task=='push':
        # Pure visual child; runtime moves this xform, never a collider or support.
        UsdGeom.Xform.Define(stage,'/World/moving_target')
        for i,(x0,y0,x1,y1) in enumerate(push_target_outline(scene)):
            flat_rect(f'/World/moving_target/edge_{i}',x0,y0,x1,y1,.0063,white)
        from .dynamic_motion import target_position
        xy=target_position(scene,0.)
        UsdGeom.Xformable(stage.GetPrimAtPath('/World/moving_target')).AddTranslateOp().Set(Gf.Vec3d(*xy,0.))
    from .asset_detail import refine
    refine(stage,scene)
    stage.GetRootLayer().customLayerData={**stage.GetRootLayer().customLayerData,
        'dynamic_asset_version':'dynamic-dev-v2','native_task_accepted':False}
    stage.GetRootLayer().Save()
    return Path(target)
