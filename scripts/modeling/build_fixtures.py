"""Task-specific machined supports, continuous track profiles and goal net."""
from pathlib import Path
import sys,json,hashlib,math
import bpy
import numpy as np
from mathutils import Quaternion
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'foundation/RoboTower/src'),str(Path(__file__).resolve().parent)]
from build_products import material,box,lathe,tube,mesh,export_asset,preview,ASSETS
from agentbenchmark.dynamic_registry import NAMES,build
from agentbenchmark.dynamic_scenes import curling, stadium

OUT=ASSETS/'models';LOCAL=ROOT/'outputs/modeling';catalog={};built={}

def screws(body,top=True):
    steel=material('fixture_fastener',(.36,.39,.40),.29,.85);slot=material('fastener_slot',(.025,.03,.03),.55,.5)
    p=body.parts[0]
    if p.kind!='box':return
    x,y,z=p.size;cx,cy,cz=p.center
    for xx in [-x/2+.004,x/2-.004]:
        for yy in [-y/2+.004,y/2-.004]:
            if min(x,y)<.020:continue
            o=lathe('countersunk_head',[(0,0),(.0014,0),(.0015,.0002),(.0012,.0005),(0,.0005)],steel,32);o.location=(cx+xx,cy+yy,cz+z/2)
            box('screw_slot',(cx+xx,cy+yy,cz+z/2+.00051),(.0018,.00028,.0001),slot,.00004)

def extraction_tool(body):
    """One carved paddle with a tapered shoulder and a rounded square grip."""
    from build_products import rounded_xy
    wood=material('carved_maple_pusher',(.78,.64,.41),.48,texture='white_oak_veneer')
    sections=[(-.060,.023,.018),(-.0595,.025,.020),(-.0585,.025,.020),
        (-.026,.025,.020),(-.022,.024,.019),(-.020,.016,.014),(-.018,.006,.006),
        (-.015,.006,.006),(.054,.006,.006),(.058,.006,.006),(.060,.004,.004)]
    points=[];faces=[];uv=[];n=64
    for x,w,h in sections:
        for i,a in enumerate(np.linspace(0,math.tau,n,endpoint=False)):
            y,z=rounded_xy(a,w,h,min(w,h)*.23)
            points.append((x,y,z+.010));uv.append((i/n,x/.12+.5))
    for j in range(len(sections)-1):
        for i in range(n):k=j*n+i;q=j*n+(i+1)%n;faces.append((k,q,q+n,k+n))
    faces.extend([tuple(reversed(range(n))),tuple((len(sections)-1)*n+i for i in range(n))])
    mesh('continuous_carved_extraction_paddle',points,faces,wood,uv,1)

def hardware(body):
    col=body.color
    paint=material('fixture_'+hashlib.sha256(str(col).encode()).hexdigest()[:8],col,.42,.15)
    for i,p in enumerate(body.parts):
        if p.kind=='box':
            r=min(.0012,min(p.size)*.15)
            if body.name.startswith('goalpost') or body.name=='crossbar':r=min(p.size)*.45
            o=box('formed_housing_'+str(i),(0,0,0),p.size,paint,r)
        elif p.kind=='cylinder':
            r,h=p.size;edge=min(.0006,r*.12,h*.12)
            o=lathe('turned_fixture',[(0,-h/2),(r-edge,-h/2),(r,-h/2+edge),(r,h/2-edge),(r-edge,h/2),(0,h/2)],paint,96)
        else:continue
        o.location=p.center;o.rotation_mode='QUATERNION';o.rotation_quaternion=Quaternion(p.q)
    if body.name.startswith(('slide_crossbeam','slide_foot')) or body.name in ['deck','start_board']:screws(body)
    if body.name.startswith('post_'):
        bearing=material('bearing_steel',(.38,.42,.44),.22,.9)
        o=lathe('pivot_bearing',[(0,-.002),(.009,-.002),(.010,-.001),(.010,.001),(.009,.002),(0,.002)],bearing,96);o.location=(0,0,.090);o.rotation_euler.x=math.pi/2
        for side in [-1,1]:
            o=lathe('bearing_endcap',[(0,0),(.004,0),(.005,.0006),(0,.0008)],bearing,64);o.location=(0,side*.013,.090);o.rotation_euler.x=side*math.pi/2

def container(body):
    paint=material('tray_'+hashlib.sha256(str(body.color).encode()).hexdigest()[:8],body.color,.42,.08)
    from build_products import rounded_xy
    p=body.parts[0];w,d=p.size[:2];bottom=p.center[2]-p.size[2]/2;floor=p.center[2]+p.size[2]/2;top=max(q.center[2]+q.size[2]/2 for q in body.parts);t=.003;r=.004
    profiles=[(bottom,w-.002,d-.002),(bottom+.001,w,d),(top-.001,w,d),(top,w-.001,d-.001),(top,w-2*t,d-2*t),(floor+.001,w-2*t,d-2*t),(floor,w-2*t-.002,d-2*t-.002)]
    points=[];fs=[];uv=[];n=128
    for j,(z,ww,dd) in enumerate(profiles):
        for i,a in enumerate(np.linspace(0,math.tau,n,endpoint=False)):points.append((*rounded_xy(a,ww,dd,r),z));uv.append((i/n,j/len(profiles)))
    for j in range(len(profiles)-1):
        for i in range(n):k=j*n+i;q=j*n+(i+1)%n;fs.append((k,q,q+n,k+n))
    fs.extend([tuple(reversed(range(n))),tuple((len(profiles)-1)*n+i for i in range(n))]);mesh('continuous_formed_tray',points,fs,paint,uv,1)

def rail(body):
    steel=material('rail_polished_steel',(.40,.44,.46),.26,.9)
    scene=build('train');p=scene.parameters;length=4*p['half_straight_m']+math.tau*p['radius_m'];side=-1 if body.name=='rail_0' else 1
    section=[(-.0015,.008),(.0015,.008),(.0015,.009),(.0005,.009),(.0005,.0135),(.0015,.0135),(.0015,.0155),(-.0015,.0155),(-.0015,.0135),(-.0005,.0135),(-.0005,.009),(-.0015,.009)]
    points=[];uv=[];fs=[];n=512
    for i,t in enumerate(np.linspace(0,length,n,endpoint=False)):
        x,y,a=stadium(t)
        for k,(u,z) in enumerate(section):off=side*.029+u;points.append((x-off*math.sin(a),y+off*math.cos(a),z));uv.append((t/.1,k/len(section)))
    m=len(section)
    for i in range(n):
        for k in range(m):fs.append((i*m+k,i*m+(k+1)%m,((i+1)%n)*m+(k+1)%m,((i+1)%n)*m+k))
    mesh('continuous_rail_profile',points,fs,steel,uv)

def net(body):
    rope=material('goal_net_cord',(.70,.68,.58),.82)
    # Coordinates are relative to the existing goal-net body. Strings connect
    # the front posts to the rear catcher, with a small natural sag.
    front=.083;back=-.057;top=.116;bottom=.008
    for x in np.linspace(-.12,.12,13):
        tube('roof_longitudinal',[(x,front+(back-front)*t,top-.003*math.sin(math.pi*t)) for t in np.linspace(0,1,20)],.00055,rope,3)
        tube('back_vertical',[(x,back-.0015*math.sin(math.pi*t),bottom+(top-bottom)*t) for t in np.linspace(0,1,20)],.00055,rope,3)
    for z in np.linspace(bottom,top,7):
        tube('back_horizontal',[(x,back,z-.0015*math.cos(x/.12*math.pi/2)) for x in np.linspace(-.12,.12,33)],.00055,rope,3)
        for x in [-.12,.12]:tube('side_horizontal',[(x,front+(back-front)*t,z-.0012*math.sin(math.pi*t)) for t in np.linspace(0,1,20)],.00055,rope,3)
    for y in np.linspace(back,front,8):
        tube('roof_cross',[(-.12,y,top),(.12,y,top)],.00055,rope,3)
        for x in [-.12,.12]:tube('side_vertical',[(x,y,bottom),(x,y,top)],.00055,rope,3)

# Only families not already handled by dedicated product source files.
SELECTION={
 'jenga':['pusher'],'cantilever':['start_board'],'rods':['catch_floor'],
 'rocker':['post_0','post_1','deck'],
 'catch':['reject_bin'],'train':['rail_0','rail_2','unload_station'],
 'goalkeeper':['board_0','board_2','goalpost_0','goalpost_2','crossbar','goal_catcher','goal_net','paddle_rest'],
 'curling':['rail_0','rail_2','pusher_rest'],
 'carry':['spoon_rest','finish','obstacle_l','obstacle_r'],'push':['pusher_rest'],
 'wipe':['staging_tray']}
selected=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if selected:
    if len(selected)!=2 or selected[1] not in SELECTION.get(selected[0],[]):
        raise ValueError('Specify a known task and fixture name')
    SELECTION={selected[0]:[selected[1]]}
    catalog=json.loads((OUT/'fixture_catalog.json').read_text())
for task,names in SELECTION.items():
    scene=curling(mode='pusher') if task=='curling' else build(task)
    if task=='catch' and not selected:names+= [b.name for b in scene.bodies if b.name.startswith(('slide_underrail','slide_crossbeam','slide_leg','slide_foot','gate_','slide_bearing'))]
    catalog.setdefault(task,{})
    for name in names:
        body=scene.mapping()[name];factory=extraction_tool if task=='jenga' and name=='pusher' else net if name=='goal_net' else rail if task=='train' and name.startswith('rail_') else container if name in ['reject_bin','unload_station','staging_tray'] else hardware
        descriptor=(task,name,[(p.kind,p.size,p.center,p.q) for p in body.parts],body.color)
        key='fixture_'+hashlib.sha256(repr(descriptor).encode()).hexdigest()[:12];catalog[task][name]=key
        bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False);factory(body);built[key]=export_asset(key,OUT)
        if name in ['deck','goal_net','staging_tray','reject_bin'] or (task=='jenga' and name=='pusher'):
            bpy.ops.wm.save_as_mainfile(filepath=str(LOCAL/'editable'/(key+'.blend')));preview(key,LOCAL/'previews')
        print(task,name,key,flush=True)
(OUT/'fixture_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
