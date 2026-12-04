"""Closed, machined acrylic apparatus and manufactured playing surfaces."""
from pathlib import Path
import sys,json,math
import bpy
import numpy as np
from mathutils import Quaternion
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'foundation/RoboTower/src'),str(Path(__file__).resolve().parent)]
from build_products import material,box,lathe,bevel,export_asset,preview,ASSETS
from sports_products import apply_boolean
from agentbenchmark.dynamic_registry import build,NAMES
from agentbenchmark.geometry import rotation

OUT=ASSETS/'models';LOCAL=ROOT/'outputs/modeling'
catalog={};manifest={}

def apply_modifiers(obj):
    bpy.context.view_layer.objects.active=obj
    for mod in list(obj.modifiers):bpy.ops.object.modifier_apply(modifier=mod.name)

def acrylic():
    mat=material('polished_acrylic',(.96,.985,1.),.055)
    bs=mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Transmission Weight'].default_value=1.;bs.inputs['IOR'].default_value=1.49
    spec=json.loads(mat['spec']);spec['glass']=True;mat['spec']=json.dumps(spec)
    return mat

def chute(body,scene):
    mat=acrylic()
    if body.name=='slide_clear':
        slab=box('single_machined_floor',(0,0,0),(.075,.46,.006),mat,.00015)
        apply_modifiers(slab)
        spans=sorted(body.parts[2:],key=lambda p:p.center[1])
        for left,right in zip(spans,spans[1:]):
            lo=left.center[1]+left.size[1]/2;hi=right.center[1]-right.size[1]/2
            cutter=box('gate_slot',(0,(lo+hi)/2,0),(.062,hi-lo,.020),mat,0)
            apply_boolean(slab,cutter)
        bevel(slab,.00012,3)
    else:
        box('polished_side_panel',(0,0,0),body.parts[0].size,mat,.00022)

def cylinder_shell(body,scene):
    p=scene.parameters;ro=p['container_outer_radius_m'];ri=p['container_inner_radius_m'];mat=acrylic()
    shell=lathe('extruded_acrylic_tube',[(ro-.0003,.04),(ro,.0403),(ro,.2497),(ro-.0003,.25),
        (ri+.0003,.25),(ri,.2497),(ri,.0403),(ri+.0003,.04),(ro-.0003,.04)],mat,256)
    apply_modifiers(shell)
    for rod in [b for b in scene.bodies if b.role=='rod']:
        center=np.asarray(rod.position)-body.position
        bpy.ops.mesh.primitive_cylinder_add(vertices=64,radius=.005,depth=.24,location=center)
        cutter=bpy.context.object;cutter.rotation_mode='QUATERNION';cutter.rotation_quaternion=Quaternion(rod.q)
        apply_boolean(shell,cutter)
    bevel(shell,.00015,3)

def playing_surface(body,scene):
    if body.name=='pitch':mat=material('pitch_short_woven_felt',(.055,.18,.095),.88,texture='cotton_jersey',tile=6)
    elif body.name=='rink':mat=material('dry_curling_polymer',(.72,.74,.72),.31)
    elif body.name=='mat':mat=material('charcoal_rubber_mat',(.07,.09,.085),.88)
    else:mat=material('worktable_laminate',(.23,.26,.25),.70)
    part=body.parts[0];box('finished_surface',part.center,part.size,mat,.0007 if body.name!='table' else .004)

for task,names in {'catch':['slide_clear','slide_wall_l','slide_wall_r'],'rods':['wall_tube'],
                   'goalkeeper':['pitch'],'curling':['rink'],'push':['mat'],'tower':['table']}.items():
    scene=build(task);catalog[task]={}
    for name in names:
        bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
        body=scene.mapping()[name]
        (cylinder_shell if name=='wall_tube' else chute if task=='catch' else playing_surface)(body,scene)
        asset='finished_'+name;manifest[asset]=export_asset(asset,OUT);catalog[task][name]=asset
        bpy.ops.wm.save_as_mainfile(filepath=str(LOCAL/'editable'/(asset+'.blend')))
        if '--preview' in sys.argv:preview(asset,LOCAL/'previews')
        print(task,name,manifest[asset],flush=True)
for task in NAMES:catalog.setdefault(task,{})['table']='finished_table'
(OUT/'finish_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
