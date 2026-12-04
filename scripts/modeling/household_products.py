"""Tableware and grocery product sources, in physical scene coordinates."""
import math
import json
import numpy as np
import bpy
from build_products import material,mesh,lathe,tube,box,surface,rounded_xy,ring_path,bevel,ASSETS

def label_material():
    m=material('packaging_print',(1,1,1),.58)
    m['spec']=json.dumps(dict(color=[1,1,1],roughness=.58,metallic=0,texture=None,tile=1,image='household_labels.png'))
    if not any(n.type=='TEX_IMAGE' for n in m.node_tree.nodes):
        n=m.node_tree.nodes.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(ASSETS/'household_labels.png'));m.node_tree.links.new(n.outputs['Color'],m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
    return m

def label(name,points,tile):
    uv=[(u*.496+.002+(tile%2)*.5,v*.496+.002+(.5 if tile<2 else 0)) for u,v in [(0,0),(1,0),(1,1),(0,1)]]
    return mesh(name,points,[(0,1,2,3)],label_material(),uv)

def plate():
    ceramic=material('warm_porcelain',(.78,.77,.70),.21)
    teal=material('cobalt_glaze',(.018,.11,.15),.22)
    lathe('wheel_thrown_porcelain',[(0,.001),(.030,.001),(.039,.001),(.0405,.0001),(.043,.0001),(.044,.002),(.052,.003),(.060,.005),(.065,.008),(.066,.010),(.0655,.0115),(.064,.012),(.062,.0117),(.058,.008),(.053,.0058),(.045,.005),(0,.005)],ceramic,128)
    lathe('hand_glazed_rim',[(.0632,.01188),(.0636,.01196),(.064,.01198),(.0645,.01193)],teal,128)

def mug():
    glaze=material('ceramic_teal',(.038,.22,.25),.23)
    foot=material('unglazed_clay',(.61,.55,.43),.8)
    lathe('continuous_cup_wall',[(0,.0015),(.022,.0015),(.023,.0003),(.026,.0003),(.028,.001),(.0298,.003),(.030,.008),(.030,.059),(.0299,.063),(.0295,.0645),(.0286,.065),(.0278,.0647),(.0272,.064),(.027,.062),(.027,.008),(.025,.0055),(0,.0055)],glaze,128)
    lathe('raw_clay_foot',[(.023,.0002),(.024,-.0001),(.0257,-.0001),(.0265,.0003)],foot,128)
    points=[]
    for t in np.linspace(0,1,120):
        a=-2.15+4.3*t;points.append((.036+.014*math.cos(a),0,.033+.021*math.sin(a)))
    tube('cast_ceramic_handle',points,.0042,glaze,6)

def teaspoon():
    steel=material('brushed_stainless',(.46,.51,.54),.22,.94)
    pts=[];uv=[];fs=[];n=32
    for j,t in enumerate(np.linspace(0,1,65)):
        y=-.0725+.098*t;width=np.interp(t,[0,.04,.12,.52,.87,1],[.0005,.0045,.0065,.006,.004,.005])
        for i in range(n):
            a=i/n*math.tau;pts.append((width*math.cos(a),y,.003+.0016*math.sin(a)+.0005*math.sin(math.pi*t)));uv.append((i/n,t))
    for j in range(64):
        for i in range(n):k=j*n+i;q=j*n+(i+1)%n;fs.append((k,k+n,q+n,q))
    fs.extend([tuple(range(n)),tuple(reversed([64*n+i for i in range(n)]))])
    mesh('forged_spoon_handle',pts,fs,steel,uv,1)
    bowl=lathe('pressed_spoon_bowl',[(0,.0008),(.006,.0009),(.011,.0015),(.014,.003),(.015,.0045),(.0146,.005),(.0138,.0046),(.010,.003),(.006,.002),(0,.0018)],steel,128)
    bowl.location.y=.030;bowl.scale.x=.94

def milk():
    paper=material('coated_paperboard',(.82,.80,.73),.64)
    blue=material('blue_cap',(.018,.10,.24),.38)
    section=[(-.022,-.045),(.022,-.045),(.022,.031),(0,.045),(-.022,.031)]
    pts=[(x,y,z) for x in [-.022,.022] for y,z in section]
    faces=[tuple(reversed(range(5))),tuple(range(5,10))]+[(i,(i+1)%5,(i+1)%5+5,i+5) for i in range(5)]
    bevel(mesh('single_folded_gable_carton',pts,faces,paper),.00024,3)
    box('heat_sealed_top_seam',(0,0,.046),(.044,.0015,.003),paper,.00035)
    for side in [-1,1]:
        y=side*.02205;p=[(-.021,y,-.043),(.021,y,-.043),(.021,y,.030),(-.021,y,.030)];label('printed_milk_carton',p if side<0 else p[::-1],0)
        tube('scored_bottom_fold',[(-.020,y,-.041),(.020,y,-.041)],.00012,paper,2)
    cap=lathe('screw_cap',[(0,0),(.006,0),(.007,.001),(.007,.004),(.0065,.005),(0,.005)],blue,96)
    cap.location=(.009,-.011,.038);cap.rotation_euler.x=math.radians(33)
    for i in range(32):
        a=i/32*math.tau
        o=tube('cap_knurl',[(.007*math.cos(a),.007*math.sin(a),z) for z in [.001,.004]],.00014,blue,2);o.location=cap.location;o.rotation_euler=cap.rotation_euler

def pasta():
    paper=material('pasta_paperboard',(.68,.49,.21),.71)
    box('folded_pasta_box',(0,0,0),(.067,.026,.090),paper,.00045)
    for side in [-1,1]:
        y=side*.01305;pts=[(-.032,y,-.043),(.032,y,-.043),(.032,y,.043),(-.032,y,.043)];label('printed_pasta_box',pts if side<0 else pts[::-1],1)
    for y in [-.011,.011]:tube('top_flap_fold',[(-.030,y,.0451),(0,0,.0451),(.030,y,.0451)],.0001,paper,2)
    tube('side_glue_seam',[(.03355,-.009,-.043),(.03355,-.009,.043)],.00012,paper,2)

def can():
    metal=material('tinplate',(.5,.55,.58),.26,.91)
    shadow=material('can_scoreline',(.06,.075,.073),.5,.6)
    lathe('drawn_tin_body',[(0,-.028),(.021,-.028),(.023,-.027),(.024,-.025),(.024,.025),(.023,.027),(.022,.028),(0,.028)],metal,128)
    for z in [-.028,.028]:lathe('double_seamed_rim',[(.0215,z-.0005),(.0235,z-.0005),(.0244,z),(.0246,z+.0004),(.0242,z+.0009),(.0225,z+.001),(.0215,z+.0005)],metal,128)
    n=128;points=[];uv=[];fs=[]
    for j,z in enumerate([-.024,.024]):
        for i in range(n+1):a=i/n*math.tau;points.append((.0241*math.cos(a),.0241*math.sin(a),z));uv.append((.002+.496*i/n,.002+.496*j))
    for i in range(n):fs.append((i,i+1,i+n+2,i+n+1))
    mesh('wrapped_paper_label',points,fs,label_material(),uv)
    for r in [.014,.020]:lathe('lid_pressed_groove',[(r,.0281),(r+.0003,.0281)],shadow,128)
    tube('pull_tab',[(.0055*math.cos(a),-.004+.008*math.sin(a),.0292) for a in np.linspace(0,math.tau,65)],.0008,metal,5)
    lathe('tab_rivet',[(0,.0282),(.0018,.0282),(.0018,.0293),(0,.0295)],metal,64)

def apple():
    skin=material('red_apple_skin',(.45,.028,.012),.31)
    stem=material('apple_stem',(.12,.065,.025),.82)
    leaf=material('apple_leaf',(.035,.15,.014),.7)
    def form(u,v):
        a=u*math.tau;b=.001+(math.pi-.002)*v
        radius=.026*(math.sin(b)**.90)*(1+.018*math.cos(5*a)*abs(math.cos(b))**3)
        z=.026*math.cos(b)-.0045*math.exp(-(b/.27)**2)+.0015*math.exp(-((b-math.pi)/.3)**2)
        radius*=1+.017*math.sin(3*a+b*2)
        return (radius*math.cos(a),radius*math.sin(a),z)
    surface('organic_apple',128,65,form,skin,1,wrap=True,reverse=True)
    tube('woody_stem',[(0,0,.022),(.0005,0,.028),(.002,.0005,.034)],.0011,stem,5)
    surface('curved_apple_leaf',33,9,lambda u,v:(.001+.016*u,(v*2-1)*.004*math.sin(math.pi*u),.030+.004*u-.0015*(v*2-1)**2*math.sin(math.pi*u)),leaf,1,.00012)
    vein=material('leaf_vein',(.15,.24,.04),.78)
    tube('leaf_midrib',[(.001+.016*t,0,.0302+.004*t) for t in np.linspace(0,1,50)],.00009,vein,2)
    # Tiny raised lenticels are sparse and vary naturally, never a tiled print.
    dot=material('apple_lenticels',(.63,.39,.16),.52)
    rng=np.random.default_rng(33)
    for i in range(300):
        u,v=rng.random(),rng.uniform(.08,.92);p=np.array(form(u,v));n=p/np.linalg.norm(p);p+=n*.00004
        tangent=np.cross(n,[0,0,1]);tangent/=np.linalg.norm(tangent);bitangent=np.cross(n,tangent);r=rng.uniform(.00004,.00012)
        pts=[p]+[p+r*(tangent*math.cos(a)+bitangent*math.sin(a)) for a in np.linspace(0,math.tau,7)[:-1]]
        mesh('lenticel',pts,[(0,j+1,(j+1)%6+1) for j in range(6)],dot)

def eggs():
    pulp=material('molded_pulp',(.43,.34,.21),.94,detail='pressed_pulp')
    # A six-cell pressed-fibre carton, including scalloped lower sockets and lid.
    profiles=[(-.018,.100,.063,.007),(-.016,.106,.068,.008),(-.003,.110,.072,.008),(.002,.112,.074,.008),(.004,.112,.074,.008),(.005,.109,.071,.008),(.007,.110,.072,.008),(.017,.108,.070,.009),(.019,.103,.065,.010)]
    pts=[];uv=[];fs=[];n=128
    for j,(z,w,d,r) in enumerate(profiles):
        for i,a in enumerate(np.linspace(0,math.tau,n,endpoint=False)):
            x,y=rounded_xy(a,w,d,r)
            scallop=.0009*math.cos(x/.036*math.tau)*math.sin((z+.018)/.037*math.pi)
            y+=math.copysign(scallop,y);pts.append((x,y,z));uv.append((i/n,j/len(profiles)))
    for j in range(len(profiles)-1):
        for i in range(n):k=j*n+i;q=j*n+(i+1)%n;fs.append((k,q,q+n,k+n))
    from agentbenchmark.household_geometry import eggs_lid_height as lid_height
    previous=(len(profiles)-1)*n
    for t in np.linspace(1,0,33)[1:-1]:
        start=len(pts)
        for i,a in enumerate(np.linspace(0,math.tau,n,endpoint=False)):
            x,y=rounded_xy(a,.103,.065,.010);x*=t;y*=t
            pts.append((x,y,lid_height(x,y)));uv.append((x/.103+.5,y/.065+.5))
        for i in range(n):j=(i+1)%n;fs.append((previous+i,previous+j,start+j,start+i))
        previous=start
    center=len(pts);pts.append((0,0,lid_height(0,0)));uv.append((.5,.5))
    fs.extend((previous+i,previous+(i+1)%n,center) for i in range(n))
    fs.append(tuple(reversed(range(n))))
    mesh('continuous_pressed_fibre_carton',pts,fs,pulp,sub=1)
    for x in [-.031,.031]:box('locking_lug',(x,-.0367,.003),(.014,.0025,.008),pulp,.002)
    sticker=surface('conforming_paper_sleeve',33,45,lambda u,v:(-.021+.042*u,-.029+.058*v,lid_height(-.021+.042*u,-.029+.058*v)+.00012),label_material(),1)
    for value in sticker.data.uv_layers.active.data:value.uv=(.502+value.uv.x*.496,.002+value.uv.y*.496)
    tube('lid_closure_seam',ring_path(.111,.073,.008,.0055),.0003,pulp,3,True)

BUILDERS={'plate':plate,'mug':mug,'teaspoon':teaspoon,'milk':milk,'pasta':pasta,'can':can,'apple':apple,'eggs':eggs}
