"""Rebuild solid wood, cast tokens and metal hardware from task dimensions.
Simple manufactured shapes remain dimensionally simple; grain and edge tooling
follow the solid rather than substituting a decorative atlas for construction.
"""
from pathlib import Path
import sys,json,math,hashlib
import bpy
import numpy as np
from mathutils import Quaternion
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'foundation/RoboTower/src'),str(Path(__file__).resolve().parent)]
from build_products import material,mesh,box,lathe,tube,bevel,export_asset,preview,ASSETS
from agentbenchmark.dynamic_registry import build
from agentbenchmark.product_meshes import union_outline,triangulate

OUT=ASSETS/'models';LOCAL=ROOT/'outputs/modeling';catalog={};built={}

def wood_solid(body):
    wood=material('solid_oak',(.72,.57,.34),.46,texture='white_oak_veneer')
    if len(body.parts)>1:
        outline=union_outline(body.parts);n=len(outline);lo=min(p.center[2]-p.size[2]/2 for p in body.parts);hi=max(p.center[2]+p.size[2]/2 for p in body.parts)
        pts=[(x,y,z) for z in [lo,hi] for x,y in outline]
        caps=triangulate(outline);faces=[f[::-1] for f in caps]+[[i+n for i in f] for f in caps]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
        o=mesh('cut_from_single_blank',pts,faces,wood);bevel(o,.0006,5)
    else:
        p=body.parts[0];o=box('machined_wood_blank',p.center,p.size,wood,min(.0006,min(p.size)*.06))
    axis=int(np.argmax(np.ptp(np.array([v.co[:] for v in o.data.vertices]),axis=0)))
    # Longitudinal grain does not turn 90 degrees on adjacent side faces.
    for face in o.data.polygons:
        normal_axis=int(np.argmax(np.abs(face.normal)))
        axes=[i for i in range(3) if i!=normal_axis]
        if axis in axes:axes=[i for i in axes if i!=axis]+[axis]
        for li in face.loop_indices:
            p=o.data.vertices[o.data.loops[li].vertex_index].co
            o.data.uv_layers.active.data[li].uv=(p[axes[0]]/.12+.43,p[axes[1]]/.30+.51)

def solid(body):
    paint=material('token_'+hashlib.sha256(str(body.color).encode()).hexdigest()[:8],body.color,.37)
    if len(body.parts)>1 and all(p.kind=='box' for p in body.parts):
        outline=union_outline(body.parts);n=len(outline);lo=min(p.center[2]-p.size[2]/2 for p in body.parts);hi=max(p.center[2]+p.size[2]/2 for p in body.parts);pts=[(x,y,z) for z in [lo,hi] for x,y in outline]
        caps=triangulate(outline);fs=[f[::-1] for f in caps]+[[i+n for i in f] for f in caps]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
        o=mesh('cast_single_piece',pts,fs,paint);bevel(o,.0007,5)
    else:
        p=body.parts[0]
        if p.kind=='box':box('finished_solid',p.center,p.size,paint,.0007)
        elif p.kind=='cylinder':
            r,h=p.size;o=lathe('turned_solid',[(0,-h/2),(r-.001,-h/2),(r,-h/2+.001),(r,h/2-.001),(r-.001,h/2),(0,h/2)],paint,128);o.location=p.center;o.rotation_mode='QUATERNION';o.rotation_quaternion=Quaternion(p.q)

def rod(body):
    metal=material('rod_satin_steel',(.40,.44,.46),.3,.92);rubber=material('rod_rubber_grip',(.028,.038,.033),.76)
    for index,p in enumerate(body.parts):
        r,h=p.size;o=lathe('steel_shaft' if index==0 else 'molded_grip',[(0,-h/2),(r-.0005,-h/2),(r,-h/2+.0005),(r,h/2-.0005),(r-.0005,h/2),(0,h/2)],metal if index==0 else rubber,96);o.location=p.center;o.rotation_mode='QUATERNION';o.rotation_quaternion=Quaternion(p.q)
        if index==1:
            for z in np.linspace(-h/2+.003,h/2-.003,7):
                o=lathe('grip_knurl',[(r,z-.0003),(r+.0002,z),(r,z+.0003)],rubber,96);o.location=p.center

def domino(body):
    resin=material('domino_resin_'+hashlib.sha256(str(body.color).encode()).hexdigest()[:8],body.color,.3);ivory=material('inlaid_ivory',(.74,.73,.66),.42)
    p=body.parts[0];box('molded_domino',p.center,p.size,resin,.0008)
    number=int(body.name.split('_')[-1]);layouts=[[(0,0)],[(-1,-1),(1,1)],[(-1,-1),(0,0),(1,1)],[(-1,-1),(-1,1),(1,-1),(1,1)]]
    for side in [-1,1]:
        x=side*.00605;tube('central_score',[(x,-.011,0),(x,.011,0)],.0002,ivory,3)
        for half in [-1,1]:
            for y,z in layouts[(number+(half>0))%4]:
                obj=lathe('inlaid_pip',[(0,0),(.0015,0),(.0016,.00008),(0,.0001)],ivory,32);obj.rotation_euler.y=side*math.pi/2;obj.location=(x,y*.007,half*.014+z*.006)

def eligible(task,body):
    if body.name=='table':return None
    if task in ['tower','jenga','cantilever'] and body.role=='material':return wood_solid
    if task=='train' and body.name.startswith('tie_'):return wood_solid
    if task=='rods' and body.role=='rod':return rod
    if task=='domino':return domino
    if task=='rocker' and body.role=='material':return solid
    if task=='train' and body.role=='cargo':return solid
    if task=='push' and body.name=='slider':return solid
    return None

for task in ['tower','jenga','cantilever','rods','rocker','domino','train','push']:
    catalog[task]={}
    for body in build(task).bodies:
        factory=eligible(task,body)
        if not factory:continue
        descriptor=(factory.__name__,[(p.kind,p.size,p.center,p.q) for p in body.parts],body.color if factory!=wood_solid else None,int(body.name.split('_')[-1])%4 if task=='domino' else None)
        key=hashlib.sha256(repr(descriptor).encode()).hexdigest()[:12];name='stock_'+key;catalog[task][body.name]=name
        if name in built:continue
        bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False);factory(body)
        built[name]=export_asset(name,OUT)
        if '--preview' in sys.argv and len([k for k in built if k.startswith('stock_')])<=5:
            (LOCAL/'editable').mkdir(parents=True,exist_ok=True);bpy.ops.wm.save_as_mainfile(filepath=str(LOCAL/'editable'/(name+'.blend')))
            preview(name,LOCAL/'previews')
        print(task,body.name,name,flush=True)
(OUT/'stock_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
