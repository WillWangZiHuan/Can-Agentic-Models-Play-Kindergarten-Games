"""Live, non-colliding optical path in the native RGB scene."""
import math

from pxr import Gf, Sdf, UsdGeom, UsdShade

from .appearance import pbr
from .household_meshes import Surfaces


class BeamDisplay:
    def __init__(self, stage, root):
        self.segments = []
        for name in ('incident','reflected'):
            shaft = UsdGeom.Xform.Get(stage, root+'/beam/'+name)
            self.segments.append((shaft,shaft.GetOrderedXformOps()[0]))
        self.spot = UsdGeom.Xform.Get(stage,root+'/spot')
        self.spot_position = self.spot.GetOrderedXformOps()[0]

    @classmethod
    def create(cls, stage, root):
        for name,brightness in [('incident',880.),('reflected',650.),('spot',3800.)]:
            is_spot=name=='spot'
            path=root+'/spot' if is_spot else root+'/beam/'+name
            shape=UsdGeom.Xform.Define(stage,path)
            if is_spot:
                shape.AddTranslateOp()
                shape.AddScaleOp().Set(Gf.Vec3f(.029,.00018,.029))
            else:
                shape.AddTransformOp()
            mat=pbr(stage,path+'_material',(.77,.63,.37),roughness=1.)
            shader=UsdShade.Shader.Get(stage,path+'_material/Surface')
            surfaces=Surfaces(stage)
            surfaces.texture(mat,'pbr/'+('spot_falloff.png' if is_spot else 'shaft_falloff.png'),opacity=True)
            shader.GetInput('opacity_constant').Set(.88 if is_spot else .095)
            shader.CreateInput('enable_emission',Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput('emissive_color',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.,.79,.48))
            shader.CreateInput('emissive_intensity',Sdf.ValueTypeNames.Float).Set(brightness)
            uv=[(0,0),(1,0),(1,1),(0,1)]
            if is_spot:
                points=[(-.5,0,-.5),(.5,0,-.5),(.5,0,.5),(-.5,0,.5)]
                meshes=[surfaces.mesh(path+'/illumination',points,[[0,1,2,3]],mat,uv)]
            else:
                meshes=[]
                for i in range(4):
                    a=i*math.pi/4
                    x,y=.5*math.cos(a),.5*math.sin(a)
                    points=[(-x,-y,-.5),(x,y,-.5),(x,y,.5),(-x,-y,.5)]
                    meshes.append(surfaces.mesh(path+f'/slice_{i}',points,[[0,1,2,3]],mat,uv))
            for mesh in meshes:
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('doNotCastShadows',Sdf.ValueTypeNames.Bool).Set(True)
        return cls(stage,root)

    def update(self, source, hit, end, screen):
        for (shape,transform),start,finish in zip(self.segments,(source,hit),(hit,end)):
            if finish is None:
                shape.MakeInvisible()
                continue
            a,b = Gf.Vec3d(*start),Gf.Vec3d(*finish)
            axis = b-a
            if axis.GetLength()<1e-7:
                shape.MakeInvisible()
                continue
            scale = Gf.Matrix4d().SetScale(Gf.Vec3d(.047,.047,axis.GetLength()))
            rotation = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),axis.GetNormalized()))
            transform.Set(scale*rotation*Gf.Matrix4d().SetTranslate((a+b)*.5))
            shape.MakeVisible()
        if screen is None:
            self.spot.MakeInvisible()
        else:
            self.spot_position.Set(Gf.Vec3d(*screen)-Gf.Vec3d(0,.002,0))
            self.spot.MakeVisible()
