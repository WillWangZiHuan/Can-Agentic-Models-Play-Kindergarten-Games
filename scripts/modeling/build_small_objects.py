"""Leather-panel football, molded balls, turned pucks and porous crumbs."""
from pathlib import Path
import sys,json,math,hashlib
import bpy
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'foundation/RoboTower/src'),str(Path(__file__).resolve().parent)]
from build_products import material,mesh,lathe,tube,surface,export_asset,preview,ASSETS
from agentbenchmark.dynamic_registry import build
OUT=ASSETS/'models';LOCAL=ROOT/'outputs/modeling';catalog={};built={}

def ball(body):
    m=material('ball_scene_color',(.10,.35,.12),.31)
    spec=json.loads(m['spec']);spec['scene_color']=True;m['spec']=json.dumps(spec)
    r=body.parts[0].size[0]
    profile=[(r*math.sin(t),r*math.cos(t)) for t in np.linspace(math.pi,0,65)]
    lathe('molded_spherical_shell',profile,m,128)
    tube('fine_molding_seam',[(r*math.cos(a),r*math.sin(a),0) for a in np.linspace(0,math.tau,193)],.000025,m,2)

def football(body):
    r=body.parts[0].size[0]
    black=material('football_black_leather',(.015,.018,.018),.57,detail='pebbled_leather')
    white=material('football_ivory_leather',(.76,.75,.69),.53,detail='pebbled_leather')
    seam=material('football_recessed_seams',(.022,.024,.023),.74)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1,radius=1)
    ico=bpy.context.object;v=np.array([p.co[:] for p in ico.data.vertices]);f=[list(p.vertices) for p in ico.data.polygons]
    edges=set(tuple(sorted((a,b))) for face in f for a,b in zip(face,face[1:]+face[:1]))
    bpy.data.objects.remove(ico,do_unlink=True)
    directed={}
    for a,b in edges:
        for i,j in [(a,b),(b,a)]:
            p=(2*v[i]+v[j])/3;directed[i,j]=p/np.linalg.norm(p)
    panels=[]
    for i in range(len(v)):
        ps=np.array([p for (a,b),p in directed.items() if a==i]);normal=v[i]/np.linalg.norm(v[i]);u=ps[0]-normal*np.dot(ps[0],normal);u/=np.linalg.norm(u);w=np.cross(normal,u)
        ps=ps[np.argsort(np.arctan2(ps@w,ps@u))];panels.append((ps,black))
    for a,b,c in f:panels.append((np.array([directed[a,b],directed[b,a],directed[b,c],directed[c,b],directed[c,a],directed[a,c]]),white))
    lathe('dark_recessed_bladder',[(r*.991*math.sin(t),r*.991*math.cos(t)) for t in np.linspace(math.pi,0,65)],seam,128)
    for index,(polygon,mat) in enumerate(panels):
        center=polygon.mean(axis=0);center/=np.linalg.norm(center)
        if np.dot(np.cross(polygon[1]-polygon[0],polygon[2]-polygon[1]),center)<0:polygon=polygon[::-1]
        # Each leather panel has its own rounded boundary and spherical bulge.
        boundary=[]
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            for t in np.linspace(0,1,9,endpoint=False):
                p=(1-t)*a+t*b;p=center*.012+p*.988;boundary.append(p/np.linalg.norm(p))
        n=len(boundary);points=[center*(r+.000055)];uv=[(.5,.5)];fs=[]
        axis=polygon[0]-center*np.dot(polygon[0],center);axis/=np.linalg.norm(axis);other=np.cross(center,axis)
        for j in range(1,9):
            blend=j/8
            for q in boundary:
                p=(1-blend)*center+blend*q;p/=np.linalg.norm(p)
                radius=r+.000055*(1-blend*blend)-.000025*blend**12
                points.append(p*radius);uv.append((.5+np.dot(p,axis),.5+np.dot(p,other)))
        fs.extend((0,1+i,1+(i+1)%n) for i in range(n))
        for j in range(7):
            for i in range(n):k=1+j*n+i;q=1+j*n+(i+1)%n;fs.append((k,k+n,q+n,q))
        mesh('leather_panel_'+str(index),points,fs,mat,uv)

def puck(body):
    metal=material('puck_metal',(.43,.46,.46),.23,.9)
    resin=material('puck_'+hashlib.sha256(str(body.color).encode()).hexdigest()[:8],body.color,.28)
    r,h=body.parts[0].size
    lathe('turned_resin_puck',[(0,-h/2),(.021,-h/2),(.025,-h/2+.0004),(r,-h/2+.0015),(r,h/2-.002),(.026,h/2-.0007),(.024,h/2),(0,h/2)],resin,128)
    for radius in [.022,.0245]:lathe('engraved_concentric_ring',[(radius,h/2+.00002),(radius+.00023,h/2+.00002)],metal,128)

def crumb(body):
    p=body.parts[0];size=np.array(p.size if p.kind=='box' else [p.size[0]*2]*3)
    bread=material('bread_'+body.name,body.color,.96)
    seed=int(body.name.split('_')[-1]);phase=seed*.71
    def form(u,v):
        a=u*math.tau;b=.0001+v*(math.pi-.0002)
        n=np.array([math.cos(a)*math.sin(b),math.sin(a)*math.sin(b),math.cos(b)])
        power=.55 if p.kind=='box' else 1
        q=np.sign(n)*abs(n)**power
        noise=.95+.027*math.sin(9*a+phase)*math.sin(11*b)+.018*math.sin(21*a-7*b+phase)
        return q*size*.5*noise
    surface('torn_bread_crumb',80,49,form,bread,1,wrap=True,reverse=True)
    dark=material('bread_open_pores',tuple(c*.52 for c in body.color),.98)
    # Sparse dark porous pits, embedded as shallow discs on irregular crust.
    rng=np.random.default_rng(seed+91)
    for k in range(18):
        u=rng.random();v=rng.uniform(.1,.9);point=np.array(form(u,v));normal=point/(size*.5);normal/=np.linalg.norm(normal)
        axis=np.cross(normal,[0,0,1]);axis/=np.linalg.norm(axis);other=np.cross(normal,axis);rad=rng.uniform(.00008,.00019)
        points=[point+normal*.00001]+[point+normal*.000012+rad*(axis*math.cos(a)+other*math.sin(a)) for a in np.linspace(0,math.tau,9)[:-1]]
        mesh('crumb_pore',points,[(0,j+1,(j+1)%8+1) for j in range(8)],dark)

for task in ['rods','catch','carry','goalkeeper','curling','sweep']:
    catalog[task]={}
    for body in build(task).bodies:
        if body.role in ['projectile','ball']:factory=football if task=='goalkeeper' else ball
        elif body.role=='puck':factory=puck
        elif body.role=='debris':factory=crumb
        else:continue
        key='small_'+hashlib.sha256(repr((factory.__name__,body.parts,body.color if factory in [puck,crumb] else None)).encode()).hexdigest()[:12]
        catalog[task][body.name]=key
        if key in built:continue
        bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False);factory(body);built[key]=export_asset(key,OUT)
        if '--preview' in sys.argv and (factory in [football,puck] or body.name=='crumb_00'):
            bpy.ops.wm.save_as_mainfile(filepath=str(LOCAL/'editable'/(key+'.blend')));preview(key,LOCAL/'previews')
        print(task,body.name,key,flush=True)
(OUT/'small_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
