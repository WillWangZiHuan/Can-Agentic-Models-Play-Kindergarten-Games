"""Shared work surface and photographic lighting for every AgentBenchmark task."""
import os
from pathlib import Path

from .appearance import ASSETS, pbr


def bench_surface(stage):
    from pxr import Sdf, UsdShade
    from .household_meshes import Surfaces
    mat=pbr(stage,'/World/BenchFinish',(.15,.17,.16),roughness=.65)
    shader=UsdShade.Shader.Get(stage,'/World/BenchFinish/Surface')
    root=Path(stage.GetRootLayer().realPath).parent
    asset=Sdf.AssetPath(os.path.relpath(ASSETS/'pbr/worktop_albedo.jpg',root))
    shader.CreateInput('diffuse_texture',Sdf.ValueTypeNames.Asset).Set(asset)
    shader.CreateInput('project_uvw',Sdf.ValueTypeNames.Bool).Set(False)
    Surfaces(stage).mesh('/World/bench_surface',[(-.698,-.598,.0001),(.698,-.598,.0001),
                    (.698,.498,.0001),(-.698,.498,.0001)],[(0,1,2,3)],mat,[(0,0),(1,0),(1,1),(0,1)])


def light_rig(stage, hdr, root='/World/StudioLighting', offset=(0,0,0)):
    from pxr import Gf, UsdLux
    dome=UsdLux.DomeLight.Define(stage,root+'/Studio')
    dome.CreateTextureFileAttr(str(hdr))
    dome.CreateTextureFormatAttr('latlong')
    dome.CreateIntensityAttr(750.)
    for name,xyz,look,width,height,power,temp in [
        ('Key',(-.54,-.42,.82),(0,-.17,.03),.53,.38,1450.,4800.),
        ('Rim',(.48,.32,.62),(0,-.19,.10),.42,.17,1150.,6300.)]:
        rect=UsdLux.RectLight.Define(stage,root+'/'+name)
        rect.CreateWidthAttr(width)
        rect.CreateHeightAttr(height)
        rect.CreateIntensityAttr(power)
        rect.CreateEnableColorTemperatureAttr(True)
        rect.CreateColorTemperatureAttr(temp)
        eye=Gf.Vec3d(*xyz)+Gf.Vec3d(*offset)
        center=Gf.Vec3d(*look)+Gf.Vec3d(*offset)
        rect.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,center,Gf.Vec3d(0,0,1)).GetInverse())
