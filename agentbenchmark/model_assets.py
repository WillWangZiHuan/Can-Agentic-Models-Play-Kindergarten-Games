"""Load baked product meshes; Blender is only required for source editing."""
import json
import os
from pathlib import Path
import numpy as np
from .appearance import ASSETS,pbr,acrylic
from .household_meshes import Surfaces


def remove_display_geometry(stage,body):
    from pxr import UsdGeom,UsdPhysics
    root=stage.GetPrimAtPath('/World/'+body)
    if not root:raise ValueError(f'Missing visual parent: {body}')
    for child in list(root.GetChildren()):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            UsdGeom.Imageable(child).MakeInvisible()
        elif child.IsA(UsdGeom.Imageable) and child.GetName()!='damage':stage.RemovePrim(child.GetPath())


def replace_visual(stage,body,asset,color,*,stained=False):
    """Replace a body's display geometry, preserving authored collision shapes."""
    from pxr import Sdf,Tf,UsdShade
    remove_display_geometry(stage,body)
    surfaces=Surfaces(stage);parent=Path(stage.GetRootLayer().realPath).parent
    with np.load(ASSETS/'models'/(asset+'.npz'),allow_pickle=False) as data:
        materials=json.loads(str(data['materials']))
        for i,spec in enumerate(materials):
            path='/World/RebuiltLooks/'+Tf.MakeValidIdentifier(spec['material'])+('_'+body if stained or spec.get('scene_color') else '')
            tint=color if stained or spec.get('scene_color') else spec['color']
            material=acrylic(stage,path) if spec.get('glass') else pbr(stage,path,tint,roughness=spec['roughness'],metallic=spec['metallic'])
            shader=UsdShade.Shader.Get(stage,path+'/Surface')
            shader.CreateInput('round_edges_radius',Sdf.ValueTypeNames.Float).Set(0.)
            if 'opacity' in spec:
                shader.CreateInput('enable_opacity',Sdf.ValueTypeNames.Bool).Set(True)
                shader.CreateInput('opacity_constant',Sdf.ValueTypeNames.Float).Set(spec['opacity'])
                shader.CreateInput('opacity_threshold',Sdf.ValueTypeNames.Float).Set(0.)
            def texture(input_name,file):
                attr=shader.CreateInput(input_name,Sdf.ValueTypeNames.Asset)
                attr.Set(Sdf.AssetPath(os.path.relpath(ASSETS/file,parent)))
                attr.GetAttr().SetMetadata('colorSpace','sRGB' if input_name=='diffuse_texture' else 'raw')
            if spec.get('texture'):
                base='pbr/'+spec['texture']
                texture('diffuse_texture',base+'_diff.jpg');texture('normalmap_texture',base+'_nor_gl.jpg');texture('reflectionroughness_texture',base+'_rough.jpg')
                shader.CreateInput('diffuse_tint',Sdf.ValueTypeNames.Color3f).Set(tuple(tint))
                shader.CreateInput('albedo_desaturation',Sdf.ValueTypeNames.Float).Set(1.)
                shader.CreateInput('reflection_roughness_texture_influence',Sdf.ValueTypeNames.Float).Set(1.)
                shader.CreateInput('bump_factor',Sdf.ValueTypeNames.Float).Set(.4)
                shader.CreateInput('flip_tangent_u',Sdf.ValueTypeNames.Bool).Set(False)
                shader.CreateInput('flip_tangent_v',Sdf.ValueTypeNames.Bool).Set(False)
            if spec.get('image'):texture('diffuse_texture',spec['image'])
            if spec.get('detail'):
                base='pbr/'+spec['detail']
                texture('normalmap_texture',base+'_nor_gl.png')
                texture('reflectionroughness_texture',base+'_rough.png')
                shader.CreateInput('reflection_roughness_texture_influence',Sdf.ValueTypeNames.Float).Set(1.)
                shader.CreateInput('bump_factor',Sdf.ValueTypeNames.Float).Set(1.)
                shader.CreateInput('flip_tangent_u',Sdf.ValueTypeNames.Bool).Set(False)
                shader.CreateInput('flip_tangent_v',Sdf.ValueTypeNames.Bool).Set(False)
            shader.CreateInput('project_uvw',Sdf.ValueTypeNames.Bool).Set(False)
            points=data[f'{i}_points'];uv=data[f'{i}_uv']*spec.get('tile',1)
            surfaces.mesh(f'/World/{body}/rebuilt/part_{i}',points,data[f'{i}_triangles'].tolist(),material,uv,normals=data[f'{i}_normals'])
