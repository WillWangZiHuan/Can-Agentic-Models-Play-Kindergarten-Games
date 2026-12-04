"""Render the same screen geometry and inventory limits used by the reducer."""
import json

from .challenge_evaluation import target
from .appearance import ASSETS, pbr


def decorate(stage, scene):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    p=scene.parameters
    def marker(name, position, dims, color, sphere=False):
        path='/World/'+name
        if sphere:
            shape=UsdGeom.Sphere.Define(stage,path)
            shape.CreateRadiusAttr(1.)
        else:
            shape=UsdGeom.Cube.Define(stage,path)
            shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddScaleOp().Set(Gf.Vec3d(*dims))
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(pbr(stage,path+'_paint',color))
        return shape
    if scene.task=='mirror':
        radius=p['target_radius']
        point=target(p,0)
        point[1]-=.001
        marker('target',point,(radius,.0007,radius),(.05,.72,.28),True)
        from types import SimpleNamespace
        from .beam_display import BeamDisplay
        from .challenge_optics import optical_path
        mirror=scene.mapping()['mirror']
        frame=SimpleNamespace(poses={'mirror':[*mirror.position,*mirror.q]},robot_boxes=[])
        BeamDisplay.create(stage,'/World').update(p['source'],*optical_path(p,frame))
    elif scene.task=='rollers':
        x,y=p['goal_x'],p['goal_y']
        hx,hy=p['goal_half_size']
        for i,sign in enumerate((-1,1)):
            marker(f'end_x_{i}',(x+sign*hx,y,.0003),(.003,2*hy,.0005),(.2,.78,.46))
            marker(f'end_y_{i}',(x,y+sign*hy,.0003),(2*hx,.003,.0005),(.2,.78,.46))
    elif scene.task=='bins':

        for i,x in enumerate(p['bin_x']):
            for k,h in enumerate(p['level_band_m']):
                marker(f'level_{i}_{k}',(x,p['bin_y']-.035,p['bin_floor']+h),
                       (.079,.001,.0014),(.70,.40,.08) if k else (.075,.19,.22))
            marker(f'backing_{i}',(x,p['bin_y']+.0358,p['bin_floor']+.056),
                   (.089,.0015,.114),(.77,.84,.82))
            for edge in (-1,1):
                marker(f'corner_{i}_{int(edge>0)}',(x+edge*.045,p['bin_y']-.0345,p['bin_floor']+.057),
                       (.0018,.002,.115),(.44,.54,.54))
            for j in range(11):
                marker(f'gauge_{i}_{j}',(x-.033,p['bin_y']-.035,p['bin_floor']+.009+j*.009),
                       (.010 if j%2==0 else .005,.001,.0008),(.07,.12,.13))
        from .water_tanks import WaterTanks
        from .water_display import WaterDisplay
        WaterDisplay(stage,'/World',WaterTanks(p))
    from .model_assets import replace_visual
    catalog=json.loads((ASSETS/'models/challenge_catalog.json').read_text())[scene.task]
    for body in scene.bodies:
        if scene.task=='pedestal' and body.name not in ('table','platform','cargo_0'):
            from .household_meshes import Surfaces
            surfaces=Surfaces(stage)
            paint=pbr(stage,'/World/'+body.name+'/Finish',body.color,roughness=.45,metallic=.22)
            rubber=pbr(stage,'/World/'+body.name+'/Sole',(.048,.056,.052),roughness=.8)
            for i,part in enumerate(body.parts):
                mat=rubber if i==0 else paint
                mesh=surfaces.rounded_box('/World/'+body.name+f'/rebuilt/part_{i}',(0,0,0),part.size,.0012,mat)
                mesh.AddTranslateOp().Set(Gf.Vec3d(*part.center))
                mesh.AddOrientOp().Set(Gf.Quatf(part.q[0],Gf.Vec3f(*part.q[1:])))
                UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/{body.name}/shape_{i}')).MakeInvisible()
            continue
        if body.name=='roller_dock':
            # Ribs vary with the seeded start side. Their mm-scale visual mesh
            # follows each authored collider, including the mirrored layout.
            from .household_meshes import Surfaces
            surfaces=Surfaces(stage)
            mat=pbr(stage,'/World/DockRubber',(.047,.050,.048),roughness=.82)
            for i,part in enumerate(body.parts):
                surfaces.rounded_box(f'/World/roller_dock/rebuilt/rib_{i}',part.center,part.size,.0003,mat)
                UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/roller_dock/shape_{i}')).MakeInvisible()
            continue
        if scene.task=='bins' and body.name not in ('table','splitter'):
            from .appearance import acrylic
            path='/World/'+body.name
            glass=acrylic(stage,path+'/Glass') if body.name.startswith('tank_') else None
            coat=pbr(stage,path+'/Finish',(.73,.79,.78) if glass else body.color,
                     roughness=.24,metallic=.68 if body.name=='water_pipe' else .24)
            from .household_meshes import Surfaces
            surfaces=Surfaces(stage)
            for i,part in enumerate(body.parts):
                mat=glass if glass and i else coat
                display=path+f'/rebuilt/part_{i}'
                if part.kind=='box':
                    surfaces.rounded_box(display,part.center,part.size,min(.0015,min(part.size)*.18),mat)
                else:
                    r,length=part.size
                    # Turned pipe fittings with beveled ends and an open bore.
                    h=length/2
                    profile=[(.73*r,-h),(.93*r,-h),(r,-h+.0005),(r,h-.0005),
                             (.93*r,h),(.73*r,h),(.73*r,-h)]
                    mesh=surfaces.lathe(display,profile,mat)
                    mesh.AddTranslateOp().Set(Gf.Vec3d(*part.center))
                    mesh.AddOrientOp().Set(Gf.Quatf(part.q[0],Gf.Vec3f(*part.q[1:])))
                UsdGeom.Imageable(stage.GetPrimAtPath(path+f'/shape_{i}')).MakeInvisible()
            continue
        replace_visual(stage,body.name,catalog[body.name],body.color)
    if scene.task=='pendulums':
        prim=stage.GetPrimAtPath('/World/pendulum_0')
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        prim.GetAttribute('physxRigidBody:enableCCD').Set(False)
    for j in scene.joints:
        if scene.task=='bins':
            joint=UsdPhysics.RevoluteJoint.Get(stage,'/World/'+j['name'])
            joint.CreateLowerLimitAttr(-38.)
            joint.CreateUpperLimitAttr(38.)
