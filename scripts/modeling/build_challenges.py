"""Build the editable mechanical assemblies and their game-ready product meshes."""
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(Path(__file__).resolve().parent)]
from build_products import ASSETS, box, export_asset, lathe, material, mesh, principled, tube
from agentbenchmark.challenge_scenes import NAMES, build

OUT=ASSETS/'models'
catalog={}
cache={}
steel=material('machined_aluminium',(.45,.49,.50),.32,.88,detail='machined_aluminium')
dark=material('anodized_graphite',(.054,.064,.067),.38,.76,detail='machined_aluminium')
rubber=material('black_nitrile',(.021,.027,.024),.74,detail='molded_polymer')
brass=material('turned_brass',(.55,.32,.105),.27,.86,detail='machined_aluminium')
teal=material('workshop_enamel',(.026,.19,.185),.34,.22,detail='molded_polymer')
amber=material('ochre_enamel',(.54,.235,.035),.39,.18,detail='molded_polymer')
wood=material('oiled_birch',(.72,.53,.31),.51,texture='white_oak_veneer',tile=2)
ply=material('endgrain',(.43,.28,.15),.57,texture='white_oak_veneer',tile=2)
white=material('satin_ivory',(.67,.67,.59),.48,detail='molded_polymer')
black=material('recess',(.012,.016,.015),.86)
sight_window=material('inspection_window',(.82,.92,.90),.32)
principled(sight_window).inputs['Alpha'].default_value=.065
spec=json.loads(sight_window['spec'])
spec['opacity']=.065
sight_window['spec']=json.dumps(spec)
silver=material('front_surface_mirror',(.93,.95,.98),.032,.99)
lens=material('optical_amber_glass',(.90,.58,.16),.13,.55)


def cub(n,center,dims,mat,edge=.001):
    return box(n,center,dims,mat,min(edge,min(dims)*.28))


def turned(n,center,profile,mat,axis=(0,0,1),sides=48):
    o=lathe(n,profile,mat,sides)
    o.modifiers.clear()  # Each shoulder and bevel is already defined by its section.
    o.location=center
    o.rotation_mode='QUATERNION'
    o.rotation_quaternion=Vector(axis).to_track_quat('Z','Y')
    return o


def pin(n,center,r,h,mat,axis=(0,0,1),sides=32):
    e=min(r*.11,h*.17,.00065)
    return turned(n,center,[(0,-h/2),(r-e,-h/2),(r,-h/2+e),(r,h/2-e),(r-e,h/2),(0,h/2)],mat,axis,sides)


def pipe(n,a,b,r,mat):
    d=np.array(b)-a
    return pin(n,(np.array(a)+b)/2,r,np.linalg.norm(d),mat,d)


def screw(center,r=.00165,axis=(0,0,1)):
    a=np.array(axis)
    pin('flush socket screw',center,r,.0007,steel,a)
    pin('hex key recess',np.array(center)+a*.00039,r*.50,.00011,black,a,6)


def label(name,file,center,w,h,plane='front'):
    mat=material(name,(1,1,1),.62)
    spec=json.loads(mat['spec']);spec['image']='pbr/'+file+'.png';mat['spec']=json.dumps(spec)
    u=np.array([1,0,0]);v=np.array([0,0,1] if plane=='front' else [0,1,0])
    points=[np.array(center)+a*w*u+b*h*v for a,b in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]
    mesh(name,points,[(0,1,2,3)],mat,[(0,0),(1,0),(1,1),(0,1)])


def support(body):
    new=body.name.startswith('new');paint=teal if new else amber
    h=.0595 if new else .060;w=.033;length=.112
    for z in (-h/2+.004,h/2-.004):
        cub('load spreader flange',(0,0,z),(w,length,.008),paint,.0015)
    cub('central web',(0,0,0),(.011,length-.004,h-.012),paint)
    for y in (-.047,-.018,.018,.047):
        cub('stiffening rib',(0,y,0),(w-.004,.004,h-.015),paint)
    stem,grip=body.parts[-2:]
    cub('sliding handle base',stem.center,stem.size,paint)
    cub('ribbed hand pad',grip.center,grip.size,rubber,.002)
    axis=int(new)
    for offset in np.linspace(-.016,.016,9):
        pos=list(grip.center)
        pos[axis]+=offset
        pos[2]+=grip.size[2]/2
        dims=[.018,.018,.0007]
        dims[axis]=.001
        cub('grip tread',pos,dims,dark,.0002)
    for y in (-.044,.044):
        screw((0,y,h/2+.0001))


def wood_deck(b):
    dims=b.parts[0].size;w,d,h=dims
    cub('laminated core',(0,0,0),(w-.001,d-.001,h-.002),ply,.0013)
    for i in range(5):
        x=(i-2)*w/5
        cub('maple decking',(x,0,h/2-.0012),(w/5-.0006,d-.001,.0024),wood,.0004)
        for y in (-d*.41,d*.41):screw((x,y,h/2),.00115)
    for side in (-1,1):
        cub('aluminium edge channel',(side*(w/2-.0012),0,0),(.0024,d,h),steel,.0005)


def case(b):
    w,d,h=b.parts[0].size
    cub('instrument case shell',(0,0,0),(w-.002,d-.002,h-.0012),teal,.0025)
    for z in (-h/2+.002,h*.28):
        cub('perimeter extrusion',(0,0,z),(w,d,.0023),steel,.001)
    for x in (-w/2+.002,w/2-.002):
        for y in (-d/2+.002,d/2-.002):
            cub('corner protector',(x,y,0),(.004,.004,h),dark,.0011)
    cub('lid carry handle',(0,0,h/2),(.014,.006,.0013),rubber,.0007)
    for x in (-.009,.009):cub('toggle latch',(x,-d/2,0),(.004,.0013,.007),steel)


def shore(b):
    w,d,h=b.parts[0].size
    cub('hardwood cribbing',(0,0,0),(w,d,h),wood,.0018)
    for z in (-h/2+.003,h/2-.003):
        cub('anti-slip shoe',(0,0,z),(w,d,.006),rubber,.001)
    for y in (-.024,.024):
        cub('green inventory stripe',(0,y,0),(w+.00012,.004,h-.012),teal,.00015)


def crate(b):
    w,d,h=.14,.096,.041
    cub('plywood box core',(0,0,0),(w-.004,d-.004,h-.003),ply)
    for i in range(5):
        x=(i-2)*w/5
        cub('individual lid boards',(x,0,h/2-.001),(w/5-.0006,d-.004,.002),wood,.0004)
    for side in (-1,1):
        for i in range(6):
            x=(i-2.5)*w/6
            cub('slatted face',(x,side*(d/2-.0012),0),(w/6-.0007,.0024,h-.002),wood)
        for z in (-h/2+.003,h/2-.003):
            cub('cleat',(0,side*(d/2-.0005),z),(w,.002,.0045),ply)
        x=side*.048
        cub('woven cargo band',(x,0,h/2+.0002),(.0055,d,.0006),rubber,.0002)
        for y in (-d/2,d/2):cub('tie band',(x,y,0),(.0055,.0008,h),rubber,.00015)
        cub('band crimp',(x,.018,h/2+.00075),(.007,.008,.001),steel)
    label('cargo stencil','handling_mark',(0,-.002,h/2+.00045),.065,.020,'top')


def roller(b):
    radius,length=b.parts[0].size
    index=int(b.name.rsplit('_',1)[1])
    side=material('debarked_oak',(.88,.72,.51),.62,texture='white_oak_veneer')
    end=material('sawn_timber',(1,1,1),.76)
    if 'image' not in json.loads(end['spec']):
        filename='pbr/timber_endgrain.png'
        end['spec']=json.dumps(dict(json.loads(end['spec']),image=filename))
        node=end.node_tree.nodes.new('ShaderNodeTexImage')
        node.image=bpy.data.images.load(str(ASSETS/filename),check_existing=True)
        end.node_tree.links.new(node.outputs['Color'],principled(end).inputs['Base Color'])

    sides=96
    angles=np.linspace(0,2*math.pi,sides+1)
    circle=np.column_stack((np.cos(angles),np.sin(angles)))
    half=length/2
    chamfer=.00065
    profile=[(radius-chamfer,-half),(radius,-half+chamfer),
             (radius,half-chamfer),(radius-chamfer,half)]
    points=[];uv=[];faces=[]
    for row,(r,z) in enumerate(profile):
        for i,(x,y) in enumerate(circle):
            points.append((r*x,r*y,z))
            # The source veneer runs along V; U meets continuously at the seam.
            uv.append((i/sides+.31*index,(z/length+.5)*.92+.23*index))
            if row and i:
                k=len(points)-1
                faces.append((k-sides-2,k-sides-1,k,k-1))
    mesh('longitudinal grain',points,faces,side,uv)
    for sign in (-1,1):
        disc=circle[:-1]
        a=.83*index+.21*sign
        planar=disc@np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
        face=range(sides) if sign>0 else reversed(range(sides))
        mesh('sawn cross section',[(x*(radius-chamfer),y*(radius-chamfer),sign*half) for x,y in disc],
             [tuple(face)],end,(.5+.49*planar).tolist())


def bollard(b):
    cub('anchor shoe',(0,0,-.029),(.045,.035,.007),dark)
    pin('rubber bumper',(0,0,0),.015,.062,amber)
    for z in (-.012,.010):pin('molded reflective ring',(0,0,z),.0151,.005,rubber)
    for x in (-.017,.017):screw((x,0,-.025),.002)


def mirror(b):
    cub('die cast hand mirror frame',(0,0,-.00055),(.103,.081,.0069),dark,.003)
    cub('front surface silver',(0,0,.00365),(.0995,.0775,.0007),silver,.0003)
    for x in (-.0498,.0498):
        for y in (-.038,.038):
            screw((x,y,.0039),.0009)
    cub('handle tang',(0,-.053,-.0004),(.016,.036,.007),steel,.0015)
    cub('moulded grip',(0,-.081,0),(.022,.058,.014),rubber,.003)
    for y in np.linspace(-.105,-.063,10):
        cub('grip flute',(0,y,.00695),(.017,.001,.0006),teal,.00025)


def optical_rest(b):
    for i,part in enumerate(b.parts):
        mat=(dark,teal,rubber,teal,rubber)[i]
        cub('optical rest',part.center,part.size,mat,.0015)
    for x in (-.035,.035):
        for y in (-.037,.037):
            screw((x,y,.0061),.002)


def lamp(b):
    axis=np.array([0,.8,-.6])
    cub('weighted base',(0,-.013,-.272),(.085,.074,.009),dark,.003)
    for x in (-.03,.03):
        for y in (-.035,.009):
            screw((x,y,-.2673),.0022)
    pin('post socket',(0,-.013,-.254),.013,.03,teal)
    pin('optical post',(0,-.013,-.128),.006,.25,steel)
    pin('post clamp',(0,-.013,-.018),.011,.023,dark)
    pin('thumbwheel',(.014,-.013,-.018),.007,.014,brass,(1,0,0))
    turned('collimator housing',(0,0,0),[(0,-.031),(.014,-.031),(.018,-.026),(.018,.010),
           (.015,.014),(.015,.026),(.013,.028),(0,.028)],dark,axis)
    for t in np.linspace(-.021,.001,6):
        pin('heat sinking fin',axis*t,.019,.0015,steel,axis)
    pin('focus ring',axis*.019,.0165,.008,amber,axis)
    pin('recessed lens',axis*.0284,.0105,.0007,lens,axis)
    label('optical model plate','optical_mark',(0,-.034,-.2673),.049,.014,'top')


def screen(b):
    w,h=.32,.30
    cub('projection surface',(0,-.001,0),(w-.014,.006,h-.014),white,.002)
    for sign in (-1,1):
        cub('bezel stile',(sign*(w/2-.0035),0,0),(.007,.009,h),dark,.0014)
        cub('bezel rail',(0,0,sign*(h/2-.0035)),(w-.007,.009,.007),dark,.0014)
        for t in (-1,1):screw((sign*(w/2-.0035),-.0048,t*(h/2-.004)),.0013,(0,-1,0))
    for i in range(-14,15):
        cub('horizontal fiducial',(i*.010,-.0046,-h/2+.004),(.00055,.0003,.0033 if i%5==0 else .0017),white,.0001)


def hopper(b):
    for x in (-.106,.106):
        cub('frame extrusion',(x,0,-.135),(.015,.022,.256),steel)
        cub('T slot channel',(x,-.0112,-.135),(.003,.0005,.244),dark)
        cub('mounting foot',(x,0,-.26),(.031,.045,.008),dark)
    cub('drive frame',(0,0,0),(.245,.023,.019),teal)
    for x in (-.061,.061):
        cub('linear bearing support',(x,-.021,0),(.016,.047,.015),dark)
    pin('ground guide rod',(0,-.039,0),.008,.145,steel,(1,0,0))
    label('meter plate','flow_mark',(0,-.012,0),.059,.016)


def wheel(b):
    for i,part in enumerate(b.parts):
        col=(teal if b.name=='magazine' else steel)
        if part.kind=='cylinder':
            r,h=part.size
            pin('drive hub' if i==0 else 'plate',part.center,r,h,col,sides=96)
        else:
            o=cub('meter pocket' if b.name=='magazine' else 'slotted annular floor',
                  part.center,part.size,col,.00045)
            o.rotation_mode='QUATERNION';o.rotation_quaternion=part.q
    if b.name=='magazine':
        pin('motor cap',(0,0,.019),.030,.012,dark)
        pin('bearing cover',(0,0,.026),.015,.003,steel)
        for i in range(6):
            a=i*math.tau/6
            screw((.050*math.cos(a),.050*math.sin(a),.0164),.0025)
        label('meter id','flow_mark',(0,-.044,.0162),.042,.012,'top')


def lever(b):
    paint=teal if b.name=='splitter' else amber
    pin('spindle bearing',(0,.001,0),.010,.020,steel,(0,1,0))
    cub('selector lever',(0,0,.0005),(.011,.010,.077),dark,.002)
    cub('thumb grip',(0,-.001,.033),(.019,.018,.024),paint,.004)
    for z in (-.004,0,.004):cub('knurled grip bar',(0,-.010,.034+z),(.014,.0009,.0011),rubber,.0003)
    pin('spindle cap',(0,-.0108,0),.006,.0027,brass,(0,-1,0))


def stand(b):
    cub('bench mounting shoe',(0,-.008,-.056),(.045,.055,.008),dark,.002)
    for x in (-.015,.015):
        for y in (-.027,.011):screw((x,y,-.052),.0024)
    pin('transmission shaft',(0,-.014,.055),.010,.020,steel,(0,1,0))
    cub('bearing pedestal',(0,0,-.012),(.024,.018,.095),teal,.002)
    pin('escutcheon',(0,0,.043),.019,.010,dark,(0,1,0))
    for a in range(-40,41,10):
        t=math.radians(a)
        tube('selector angle mark',[(math.sin(t)*r,-.0055,.043+math.cos(t)*r) for r in (.012,.016)],.00045,white,2)


def pendulum(b):
    length=b.parts[0].size[2]
    pin('precision spindle',(0,0,0),.009,.019,dark,(0,1,0))
    pin('bearing retaining screw',(0,-.0095,0),.0048,.0013,brass,(0,-1,0))
    cub('spring steel rod',(0,0,-length/2),(.006,.009,length),steel,.0016)
    pin('brass suspension collar',(0,0,-length+.022),.006,.011,brass)
    profile=[(.021*math.cos(t),.021*math.sin(t)) for t in np.linspace(-math.pi/2,math.pi/2,29)]
    turned('turned spherical bob',(0,0,-length),profile,brass,sides=72)
    for z in (-.003,0,.003):
        pin('engraved equator',(0,0,-length+z),(.021**2-z*z)**.5+.00003,.00035,dark)


def upright(b):
    cub('upright web',(0,0,.001),(.015,.019,.234),teal,.002)
    for x in (-.009,.009):
        cub('extruded rail',(x,0,0),(.004,.024,.235),steel)
    for z in (-.092,.084):
        screw((0,-.010,z),.0022,(0,-1,0))


def mouth(b):
    turned('flared stainless receiver',(0,0,0),[(.0115,0),(.0128,0),(.022,.022),
           (.022,.023),(.0206,.023),(.0115,0)],steel,sides=72)


def axle(b):
    pin('bearing carrier',(0,0,0),.011,.052,dark,(0,1,0))
    for y in (-.023,.023):
        pin('shaft shoulder',(0,y,0),.014,.005,steel,(0,1,0))
        pin('bronze bushing',(0,y-.0027,0),.007,.001,brass,(0,1,0))


def dial(b):
    w,d,h=b.parts[0].size
    cub('graduated panel',(0,0,0),(w,d,h),dark,.002)
    label('angular scale','pendulum_dial',(0,-d/2-.0002,0),w-.003,h-.003)
    for x in (-w*.45,w*.45):
        screw((x,-d/2-.0003,-h*.43),.0013,(0,-1,0))


def generic(b):
    if b.name=='table':
        cub('bench substrate',(0,0,0),b.parts[0].size,wood,.004)
        return
    for i,part in enumerate(b.parts):
        col=steel
        if b.name=='roller_dock':col=rubber
        elif b.name.startswith('bin_') and ('_pane_' in b.name or '_wall_' in b.name):col=sight_window
        elif b.name.startswith(('load_', 'feed_')):col=amber
        elif b.name.startswith(('foot_','screen_foot','outlet_','collector')):col=dark if i==0 else steel
        if part.kind=='box':
            cub('formed housing',part.center,part.size,col,.0012)
        elif part.kind=='sphere':
            r=part.size[0]
            prof=[(r*math.cos(t),r*math.sin(t)) for t in np.linspace(-math.pi/2,math.pi/2,17)]
            turned('metering pellet',part.center,prof,col,sides=32)
    if b.name.startswith('bin_') and '_wall_' in b.name:
        # Steel corner strips and end bands sit inside the rigid wall envelope.
        # They delineate the clear tube from both wrist camera directions.
        width,depth,height=b.parts[0].size
        for sign in (-1,1):
            cub('corner strip',(0,sign*(depth-.0012)/2,0),(width,.0012,height),steel,.00025)
            cub('end band',(0,0,sign*(height-.002)/2),(width,depth,.002),steel,.0003)
        for z in np.linspace(-.064,.065,9):
            cub('etched level graduation',(0,-.0137,z),(.003,.0006,.0008),white,.00012)
    if b.name=='meter_chassis':
        for x in (-.082,.082):
            screw((x,.001,.0049),.0024)
            screw((x,-.052,.008),.0024)
    if b.name.startswith('screen_foot'):
        for y in (-.03,.03):screw((0,y,.0046),.002)


def factory(b):
    name=b.name
    for prefix,builder in [('new_',support),('old_',support),('shore_',shore),('cargo_',case),
            ('mouth_',mouth),('roller_',roller),('frame_',upright),('axle_',axle),('dial_',dial),('pendulum_',pendulum)]:
        if name.startswith(prefix) and name!='roller_dock':return builder
    if name.endswith('_stand'):return stand
    return {'platform':wood_deck,'crate':crate,'bollard':bollard,'mirror':mirror,'mirror_rest':optical_rest,'lamp':lamp,
        'screen':screen,'hopper':hopper,'magazine':wheel,'feed_shuttle':wheel,'splitter':lever,'inlet':lever}.get(name,generic)


def main():
    for task in NAMES:
        catalog[task]={}
        for b in build(task).bodies:
            if b.name=='roller_dock':continue  # seed-dependent passive indexing ribs
            builder=factory(b)
            # Variants share a mesh whenever their local geometry and finish match.
            family=b.name.rstrip('0123456789_')
            key=(family,builder.__name__,repr(b.parts),b.color)
            if key not in cache:
                bpy.ops.object.select_all(action='SELECT')
                bpy.ops.object.delete(use_global=False)
                builder(b)
                asset='ch_'+hashlib.sha256(repr(key).encode()).hexdigest()[:12]
                info=export_asset(asset,OUT)
                cache[key]=asset
                print(task,b.name,info['triangles'],flush=True)
            catalog[task][b.name]=cache[key]
    (OUT/'challenge_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')


if __name__=='__main__':main()
