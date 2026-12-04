"""Visible materials only; no changes to collision, mass, friction or scoring."""
import hashlib
import os
from pathlib import Path

VERSION = 'workshop-materials-v2'
ASSETS = Path(__file__).with_name('visual_assets')


def acrylic(stage,path):
    """Closed polished PMMA solids; geometry supplies real wall thickness."""
    from pxr import Gf,Sdf,UsdShade
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
    shader.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    shader.CreateInput('glass_color',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.96,.985,1.))
    shader.CreateInput('glass_ior',Sdf.ValueTypeNames.Float).Set(1.49)
    shader.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput('depth',Sdf.ValueTypeNames.Float).Set(.1)
    shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    return material


def pbr(stage, path, color, *, roughness=.6, metallic=0., wood=False):
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/Surface')
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    def value(name, kind, data):
        shader.CreateInput(name, kind).Set(data)
    value('diffuse_color_constant', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*color))
    value('reflection_roughness_constant', Sdf.ValueTypeNames.Float, roughness)
    value('metallic_constant', Sdf.ValueTypeNames.Float, metallic)
    value('round_edges_radius', Sdf.ValueTypeNames.Float, .0006)
    if wood:
        parent = Path(stage.GetRootLayer().realPath).parent
        for name, file in [('diffuse_texture','fineline_diff.jpg'), ('normalmap_texture','fineline_norm.jpg')]:
            value(name, Sdf.ValueTypeNames.Asset, Sdf.AssetPath(os.path.relpath(ASSETS/file, parent)))
        value('project_uvw', Sdf.ValueTypeNames.Bool, True)
        value('world_or_object', Sdf.ValueTypeNames.Bool, False)
        value('texture_scale', Sdf.ValueTypeNames.Float2, Gf.Vec2f(1.,1.))
        phase = int(hashlib.sha256(path.encode()).hexdigest()[:8],16)/2**32
        value('texture_translate', Sdf.ValueTypeNames.Float2, Gf.Vec2f(phase,.37*phase))
        value('albedo_brightness', Sdf.ValueTypeNames.Float, 2.)
        value('albedo_add', Sdf.ValueTypeNames.Float, .12)
        value('diffuse_tint', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(.85,.67,.44))
        value('bump_factor', Sdf.ValueTypeNames.Float, .12)
    shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
    return material


def bind_part(stage, geometry, scene, body, index):
    from pxr import UsdShade
    color, roughness, metal, wood = body.color, .6, 0., False
    from .challenge_scenes import NAMES as CHALLENGES
    if scene.task in CHALLENGES:
        if body.name=='mirror' and index==0:
            roughness,metal=.10,.92
    elif body.role == 'rod':
        color, roughness, metal = ((.20,.24,.25),.38,.45) if index == 0 else ((.045,.10,.105),.72,0.)
    elif body.role == 'ball':
        colors = [(.65,.16,.10),(.09,.32,.39),(.78,.49,.10)]
        color, roughness = colors[int(body.name[-2:])%3], .3
    elif body.static or body.role == 'support':
        color = (.10,.14,.16) if body.name != 'deck' else (.18,.24,.25)
        roughness, metal = .55, .2
    elif scene.task in ('tower','jenga','cantilever'):
        wood = True
    elif scene.task == 'domino':
        # Keep the scene's contrasting paint on the initially fallen tiles.
        # Paint stays with the tile after repair; it is not a hidden-state cue.
        color, roughness = body.color, .55
    material = pbr(stage, f'/World/{body.name}/Appearance_{index}', color,
                   roughness=roughness, metallic=metal, wood=wood)
    UsdShade.MaterialBindingAPI.Apply(geometry.GetPrim()).Bind(material)


def bind_table(stage, prim):
    from pxr import UsdShade
    material = pbr(stage, '/World/TabletopLooks/Table', (.23,.26,.25), roughness=.82)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
