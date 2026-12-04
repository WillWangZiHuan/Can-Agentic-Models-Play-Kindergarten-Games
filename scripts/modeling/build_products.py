"""Build editable product meshes in Blender; runtime consumes compact baked NPZs.

Run with Blender --background --factory-startup --python this_file -- --output DIR.
Dimensions are metres. Meshes are visual surfaces, never automatic colliders.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
ASSETS=ROOT/'agentbenchmark/visual_assets'
MATERIALS={}

def principled(mat):
    return next(node for node in mat.node_tree.nodes if node.type=='BSDF_PRINCIPLED')

def material(name,color,roughness=.5,metallic=0,texture=None,tile=1,detail=None):
    if name in MATERIALS:return MATERIALS[name]
    m=bpy.data.materials.new(name);m.use_nodes=True
    bs=principled(m);bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Roughness'].default_value=roughness;bs.inputs['Metallic'].default_value=metallic
    m['spec']=json.dumps(dict(color=color,roughness=roughness,metallic=metallic,texture=texture,tile=tile,detail=detail))
    if texture:
        nodes=m.node_tree.nodes;links=m.node_tree.links
        uv=nodes.new('ShaderNodeTexCoord');mapping=nodes.new('ShaderNodeVectorMath');mapping.operation='SCALE';mapping.inputs[3].default_value=tile;links.new(uv.outputs['UV'],mapping.inputs[0])
        for suffix,input_name in [('diff','Base Color'),('rough','Roughness'),('nor_gl','Normal')]:
            path=ASSETS/'pbr'/f'{texture}_{suffix}.jpg'
            if not path.exists():continue
            n=nodes.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(path),check_existing=True);links.new(mapping.outputs['Vector'],n.inputs['Vector'])
            if suffix!='diff':n.image.colorspace_settings.name='Non-Color'
            if suffix=='nor_gl':
                normal=nodes.new('ShaderNodeNormalMap');normal.inputs['Strength'].default_value=.4;links.new(n.outputs['Color'],normal.inputs['Color']);links.new(normal.outputs['Normal'],bs.inputs[input_name])
            elif suffix=='diff':
                tint=nodes.new('ShaderNodeMixRGB');tint.blend_type='MULTIPLY';tint.inputs[0].default_value=1;tint.inputs[2].default_value=(*color,1);grey=nodes.new('ShaderNodeRGBToBW');links.new(n.outputs['Color'],grey.inputs[0]);links.new(grey.outputs[0],tint.inputs[1]);links.new(tint.outputs[0],bs.inputs[input_name])
            else:links.new(n.outputs['Color'],bs.inputs[input_name])
    if detail:
        nodes=m.node_tree.nodes;links=m.node_tree.links
        for suffix,input_name in [('rough','Roughness'),('nor_gl','Normal')]:
            n=nodes.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(ASSETS/'pbr'/f'{detail}_{suffix}.png'),check_existing=True)
            n.image.colorspace_settings.name='Non-Color'
            if suffix=='nor_gl':
                normal=nodes.new('ShaderNodeNormalMap');links.new(n.outputs['Color'],normal.inputs['Color']);links.new(normal.outputs['Normal'],bs.inputs[input_name])
            else:links.new(n.outputs['Color'],bs.inputs[input_name])
    MATERIALS[name]=m;return m

def mesh(name,points,faces,mat,uv=None,sub=0,thickness=0):
    data=bpy.data.meshes.new(name);data.from_pydata(points,[],faces);data.update()
    o=bpy.data.objects.new(name,data);bpy.context.collection.objects.link(o);data.materials.append(mat)
    for p in data.polygons:p.use_smooth=True
    layer=data.uv_layers.new(name='UVMap')
    for polygon in data.polygons:
        for li in polygon.loop_indices:
            vi=data.loops[li].vertex_index;v=data.vertices[vi].co
            axis=max(range(3),key=lambda k:abs(polygon.normal[k]));axes=[k for k in range(3) if k!=axis]
            layer.data[li].uv=uv[vi] if uv else (v[axes[0]]/.1,v[axes[1]]/.1)
    if sub:
        mod=o.modifiers.new('Silhouette subdivision','SUBSURF');mod.levels=sub;mod.render_levels=sub
    if thickness:
        mod=o.modifiers.new('True wall thickness','SOLIDIFY');mod.thickness=thickness;mod.offset=-1;mod.use_even_offset=False
    return o

def bevel(o,width=.001,segments=4):
    m=o.modifiers.new('Manufactured edge','BEVEL');m.width=width;m.segments=segments
    m=o.modifiers.new('Weighted surface normals','WEIGHTED_NORMAL');m.keep_sharp=True
    return o

def box(name,loc,scale,mat,r=.001):
    bpy.ops.mesh.primitive_cube_add(size=1,location=loc);o=bpy.context.object;o.name=name;o.scale=scale
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.data.materials.append(mat)
    for p in o.data.polygons:p.use_smooth=True
    bevel(o,r)
    return o

def tube(name,points,r,mat,res=4,cyclic=False):
    c=bpy.data.curves.new(name,'CURVE');c.dimensions='3D';c.resolution_u=2;c.bevel_depth=r;c.bevel_resolution=res
    sp=c.splines.new('POLY');sp.points.add(len(points)-1)
    for p,co in zip(sp.points,points):p.co=(*co,1)
    sp.use_cyclic_u=cyclic;o=bpy.data.objects.new(name,c);bpy.context.collection.objects.link(o);c.materials.append(mat);return o

def surface(name,nu,nv,func,mat,sub=1,thickness=0,uv_scale=(1,1),wrap=False,reverse=False):
    pts=[];uv=[];faces=[]
    for j in range(nv):
        v=j/(nv-1)
        for i in range(nu):
            u=i/(nu if wrap else nu-1);pts.append(func(u,v));uv.append((u*uv_scale[0],v*uv_scale[1]))
    for j in range(nv-1):
        for i in range(nu if wrap else nu-1):
            a=j*nu+i;b=j*nu+(i+1)%nu;faces.append((a,b,b+nu,a+nu))
    return mesh(name,pts,[f[::-1] for f in faces] if reverse else faces,mat,uv,sub,thickness)

def rounded_xy(a,w,d,r):
    # Arc-length parameterization samples both straight walls and corner arcs.
    arc=math.pi*r/2;lengths=[d-2*r,arc,w-2*r,arc,d-2*r,arc,w-2*r,arc]
    t=(a%math.tau)/math.tau*sum(lengths)
    for i,length in enumerate(lengths):
        if t<=length:break
        t-=length
    if i==0:return w/2,-d/2+r+t
    if i==2:return w/2-r-t,d/2
    if i==4:return -w/2,d/2-r-t
    if i==6:return -w/2+r+t,-d/2
    angle=(i//2)*math.pi/2+t/r
    cx,cy=[(w/2-r,d/2-r),(-w/2+r,d/2-r),(-w/2+r,-d/2+r),(w/2-r,-d/2+r)][i//2]
    return cx+r*math.cos(angle),cy+r*math.sin(angle)

def ring_path(w,d,r,z,n=128):return [(*rounded_xy(a,w,d,r),z) for a in np.linspace(0,2*math.pi,n,endpoint=False)]

def lathe(name,profile,mat,n=96):
    closed=profile[0]==profile[-1]
    if closed:profile=profile[:-1]
    pts=[];uv=[];faces=[];rings=[]
    for j,(r,z) in enumerate(profile):
        ring=[]
        for i in range(1 if r==0 else n):
            ring.append(len(pts))
            a=i/n*math.tau;pts.append((r*math.cos(a),r*math.sin(a),z));uv.append((i/n,j/max(1,len(profile)-1)))
        rings.append(ring)
    for lower,upper in zip(rings,rings[1:]+([rings[0]] if closed else [])):
        for i in range(n):
            k=(i+1)%n
            if len(lower)==1:faces.append((lower[0],upper[k],upper[i]))
            elif len(upper)==1:faces.append((lower[i],lower[k],upper[0]))
            else:faces.append((lower[i],lower[k],upper[k],upper[i]))
    obj=mesh(name,pts,faces,mat,uv,1)
    # Welded geometry avoids a pinched meridian; only UV loops split at U=1.
    layer=obj.data.uv_layers.active.data
    for polygon in obj.data.polygons:
        values=[layer[i].uv.x for i in polygon.loop_indices]
        if max(values)-min(values)>.5:
            for i in polygon.loop_indices:
                if layer[i].uv.x<.5:layer[i].uv.x+=1
    return obj

def bag():
    canvas=material('linen_canvas',(.69,.57,.38),.88,texture='rough_linen',tile=2)
    binding=material('olive_binding',(.19,.23,.12),.85,texture='cotton_jersey',tile=4)
    thread=material('cotton_seam',(.70,.64,.43),.85)
    # Gusseted base, lightly pulled-in middle, weighted hem. Broad woven panels
    # have low-amplitude diagonal strain folds anchored at handle attachments.
    def body(u,v):
        a=u*math.tau;z=.004+v*.139
        w=.232+.008*v;d=.170+.010*v
        x,y=rounded_xy(a,w,d,.009)
        broad=abs(y)>.070
        fold=(.0024*math.sin(8*a+v*7)+.0010*math.sin(17*a-v*11))*math.sin(math.pi*v)
        if broad:
            tension=sum(math.exp(-((x-s*.054)/.022)**2) for s in [-1,1])
            y+=math.copysign(fold+.0011*tension*math.sin(v*15)*(v**2),y)
        else:x+=math.copysign(.0018*math.sin(math.pi*v)*math.cos((y/.088)*math.pi),x)
        z+=.0026*math.sin(a*3+.8)*v**7
        return (x,y,z)
    surface('gusseted_canvas_shell',192,33,body,canvas,sub=1,thickness=.0028,uv_scale=(4.1,.9),wrap=True)
    box('reinforced_flat_base',(0,0,.002),(.23,.17,.004),binding,.0015)
    top=[body(u,1) for u in np.linspace(0,1,193)[:-1]]
    tube('rolled_top_binding',top,.00135,binding,3,True)
    for offset in (-.0028,-.005):
        tube('top_hem_stitch_'+str(offset),[(x,y,z+offset) for x,y,z in top],.00014,thread,2,True)
    for side in [-1,1]:
        # Handle keeps the required gripping aperture but bows naturally outward.
        from agentbenchmark.household_geometry import bag_handle_centers
        pts=bag_handle_centers(side).tolist()
        # A woven flattened ribbon, with double stitched edges, not a round tube.
        p=np.array(pts);verts=[];faces=[];uv=[]
        for i,c in enumerate(p):
            tangent=p[min(i+1,len(p)-1)]-p[max(i-1,0)];tangent/=np.linalg.norm(tangent)
            normal=np.cross(tangent,[0,1,0]);normal/=np.linalg.norm(normal)
            for j in range(9):
                f=-1+j/4;verts.append(c+normal*f*.007+np.array([0,side*.0003*(1-f*f),0]));uv.append((j/8,i/len(p)*9))
        for i in range(len(p)-1):
            for j in range(8):k=i*9+j;faces.append((k,k+1,k+10,k+9))
        mesh('woven_handle_'+str(side),verts,faces,binding,uv,1,.002)
        for edge in [-1,1]:
            tube(f'handle_edge_stitch_{side}_{edge}',[tuple(np.array(verts[i*9+(1 if edge<0 else 7)])+np.array([0,side*.0004,0])) for i in range(len(p))],.00015,thread,2)
        for x in [-.055,.055]:
            box('reinforced_handle_tab',(x,side*.093,.126),(.019,.0012,.028),binding,.001)
            for a,b in [((x-.006,.116),(x+.006,.136)),((x+.006,.116),(x-.006,.136))]:
                tube('cross_stitch',[(a[0],side*.094,a[1]),(b[0],side*.094,b[1])],.00014,thread,2)
    for xside in [-1,1]:
        for yside in [-1,1]:
            path=[body((.125 if xside>0 and yside>0 else .375 if xside<0 and yside>0 else .625 if xside<0 else .875),v) for v in np.linspace(.02,.99,70)]
            tube('gusset_seam',path,.0004,binding,3)

def bin():
    plastic=material('sage_polypropylene',(.19,.25,.21),.46,detail='molded_polymer')
    rubber=material('soft_foot',(.032,.038,.032),.78)
    # Molded rectangular wastebasket, continuous bottom/side curvature and rolled lip.
    profiles=[(.002,.145,.125,.008),(.003,.152,.132,.009),(.008,.158,.138,.010),(.015,.160,.140,.010),(.105,.160,.140,.010),(.112,.161,.141,.010),(.115,.164,.144,.011),(.117,.164,.144,.011),(.118,.161,.141,.010),(.118,.153,.133,.008),(.115,.152,.132,.008),(.108,.152,.132,.008),(.012,.152,.132,.008),(.007,.147,.127,.008),(.006,.138,.118,.008)]
    pts=[];faces=[];uv=[];n=128
    for j,(z,w,d,r) in enumerate(profiles):
        for i,a in enumerate(np.linspace(0,math.tau,n,endpoint=False)):
            pts.append((*rounded_xy(a,w,d,r),z));uv.append((i/n,j/len(profiles)))
    for j in range(len(profiles)-1):
        for i in range(n):a=j*n+i;b=j*n+(i+1)%n;faces.append((a,b,b+n,a+n))
    faces.append(tuple(reversed(range(n))));faces.append(tuple((len(profiles)-1)*n+i for i in range(n)))
    mesh('molded_bin_shell',pts,faces,plastic,uv,1)
    for yside in [-1,1]:
        for x in np.linspace(-.057,.057,13):
            tube('molded_vertical_flute',[(x,yside*.0703,z) for z in np.linspace(.018,.102,20)],.00035,plastic,3)
        box('inset_grip',(0,yside*.071,.102),(.047,.001,.005),rubber,.002)
    tube('base_molding',ring_path(.158,.138,.010,.010),.001,plastic,3,True)
    for x in [-.058,.058]:
        for y in [-.048,.048]:box('nonmarking_foot',(x,y,.001),(.014,.014,.002),rubber,.001)

def dustpan():
    plastic=material('petrol_molded_plastic',(.025,.28,.31),.35,detail='molded_polymer')
    grip=material('charcoal_elastomer',(.035,.045,.044),.72)
    # Unified bowl surface: the edge height rises continuously from the thin
    # front lip to the back wall, rather than assembling five rectangular panels.
    def pan(u,v):
        x=(u*2-1)*(.0675-.0018*v);y=-.084+.1415*v
        base=.001+.002*min(1,v*4)
        side=.022*(abs(u*2-1)**14)*(math.sin(math.pi/2*min(1,v*2))**2)
        back=.023*(v**18)
        return (x,y,base+side+back-side*back/.023)
    surface('swept_dustpan_bowl',65,57,pan,plastic,2,.0018,uv_scale=(1,1))
    for side in [0,1]:tube('rim_side', [pan(side,v) for v in np.linspace(.15,1,100)],.00095,plastic,4)
    tube('rim_back',[pan(u,1) for u in np.linspace(0,1,100)],.00095,plastic,4)
    box('flexible_front_blade',(0,-.081,.001),(.132,.010,.0015),grip,.00065)
    # Subdivided flattened handle with a widening neck and concave thumb bed.
    profile=[(.046,.018,.005,.027),(.051,.018,.005,.029),(.060,.014,.007,.033),(.075,.012,.008,.034),(.130,.012,.008,.034),(.150,.011,.008,.034),(.154,.008,.006,.034)]
    points=[];faces=[];uv=[];n=32
    for j,(y,rx,rz,z) in enumerate(profile):
        for i in range(n):
            a=i/n*math.tau;points.append((rx*math.cos(a),y,z+rz*math.sin(a)));uv.append((i/n,j/len(profile)))
    for j in range(len(profile)-1):
        for i in range(n):k=j*n+i;b=j*n+(i+1)%n;faces.append((k,k+n,b+n,b))
    faces.extend([tuple(range(n)),tuple(reversed([(len(profile)-1)*n+i for i in range(n)]))])
    mesh('sculpted_dustpan_handle',points,faces,plastic,uv,2)
    box('thumb_grip',(0,.111,.041),(.016,.055,.002),grip,.003)
    for y in np.linspace(.088,.134,9):tube('grip_siping',[(-.006,y,.0423),(.006,y,.0423)],.00025,plastic,3)

def brush():
    wood=material('oiled_oak',(.6,.4,.21),.43,texture='white_oak_veneer')
    bristle=material('natural_bristle',(.22,.15,.075),.83)
    # Smoothly merged head and grip outlines form a real handbrush blank.
    outline=[(-.044,-.009),(-.043,.012),(-.035,.016),(.035,.016),(.043,.012),(.044,-.009),(.036,-.016),(.018,-.019),(.012,-.035),(.011,-.110),(.008,-.117),(-.008,-.117),(-.011,-.110),(-.012,-.035),(-.018,-.019),(-.036,-.016)]
    pts=[(x,y,z) for z in [.023,.038] for x,y in outline];n=len(outline)
    faces=[tuple(reversed(range(n))),tuple(n+i for i in range(n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    o=mesh('continuous_carved_brush',pts,[f[::-1] for f in faces],wood);bevel(o,.004,5)
    rng=np.random.default_rng(48)
    for x in np.linspace(-.040,.040,15):
        for y in np.linspace(-.010,.010,4):
            for k in range(8):
                dx,dy=rng.uniform(-.001,.001,2);z=rng.uniform(.0004,.0012)
                tube('individual_tampico_fiber',[(x+dx*1.4,y+dy*1.4,z),(x+dx,y+dy,.011),(x+dx*.8,y+dy*.8,.026)],.00021,bristle,2)

def cloth():
    m=material('microfiber_cloth',(.75,.68,.40),.95,texture='cotton_jersey',tile=.8)
    seam=material('overlock_thread',(.55,.48,.24),.92)
    # Four folded terry layers with softly compressed, offset edges.
    for layer in range(4):
        z=-.0055+layer*.004
        def f(u,v):
            x=(u-.5)*.063;y=(v-.5)*.046
            edge=math.sin(math.pi*u)*math.sin(math.pi*v)
            return (x+.0004*math.sin(v*8+layer),y,z+.0014*edge+.0009*math.sin(u*15+v*7+layer)*edge)
        surface('folded_fabric_layer',33,25,f,m,2,.0035)
    for z in [-.0035,.0045]:
        surface('turned_fabric_fold',17,65,lambda u,v:(.0295+.0028*math.sin(u*math.pi),-.023+.046*v,z+.003*math.cos(u*math.pi)),m,1,.0013)
    # Visible short terry pile: actual thread loops at submillimetre spacing.
    rng=np.random.default_rng(12)
    for x in np.linspace(-.030,.029,110):
        for y in np.linspace(-.022,.022,85):
            xx=x+rng.uniform(-.00015,.00015);yy=y+rng.uniform(-.00015,.00015)
            u=xx/.063+.5;v=yy/.046+.5;edge=math.sin(math.pi*u)*math.sin(math.pi*v)
            z=.0065+.0014*edge+.0009*math.sin(u*15+v*7+3)*edge
            points=[(xx-.00011,yy,z),(xx-.00008,yy+.00003,z+.00025),(xx+.00007,yy+.00004,z+.00028),(xx+.00012,yy,z)]
            tube('terry_thread',points,.000045,m,1)
    for side in [-1,1]:
        for i in range(65):
            y=-.022+i*.0007
            tube('overlock_loop',[(side*.0305,y,.0075),(side*.032,y+.0003,.0067),(side*.031,y+.0006,.0055)],.00013,seam,2)

def export_asset(name,out,objects=None):
    if objects is None:objects=[o for o in bpy.context.scene.objects if o.type in ('MESH','CURVE')]
    groups={};dg=bpy.context.evaluated_depsgraph_get()
    for o in objects:
        ev=o.evaluated_get(dg);data=ev.to_mesh(preserve_all_data_layers=True,depsgraph=dg);data.calc_loop_triangles()
        normal_matrix=o.matrix_world.to_3x3().inverted().transposed()
        uv=data.uv_layers.active
        for tri in data.loop_triangles:
            mat=data.materials[tri.material_index] if data.materials else None
            key=mat.name if mat else 'default';g=groups.setdefault(key,dict(points=[],normals=[],uv=[]))
            for li in tri.loops:
                loop=data.loops[li];v=o.matrix_world@data.vertices[loop.vertex_index].co
                normal=normal_matrix@data.corner_normals[li].vector;normal.normalize()
                g['points'].append(tuple(v));g['normals'].append(tuple(normal));g['uv'].append(tuple(uv.data[li].uv) if uv else (v.x/.1,v.y/.1))
        ev.to_mesh_clear()
    arrays={};meta=[]
    for i,(mat,g) in enumerate(groups.items()):
        packed=np.column_stack([g['points'],g['normals'],g['uv']]).astype(np.float32)
        unique,inverse=np.unique(packed,axis=0,return_inverse=True)
        arrays[f'{i}_points']=unique[:,:3];arrays[f'{i}_normals']=unique[:,3:6];arrays[f'{i}_uv']=unique[:,6:8]
        arrays[f'{i}_triangles']=inverse.astype(np.int32).reshape(-1,3)
        meta.append(dict(material=mat,**json.loads(bpy.data.materials[mat]['spec'])))
    arrays['materials']=np.array(json.dumps(meta))
    temporary=out/(name+'.tmp.npz');np.savez_compressed(temporary,**arrays);temporary.replace(out/(name+'.npz'))
    return {'asset':name,'triangles':sum(len(g['points'])//3 for g in groups.values()),'materials':len(groups),'bytes':(out/(name+'.npz')).stat().st_size}

def preview(name,out,focus=None,azimuth=0.):
    original_objects=set(bpy.context.scene.objects)
    objs=[o for o in bpy.context.scene.objects if o.type in ('MESH','CURVE')]
    bbox=[o.matrix_world@Vector(c) for o in objs for c in o.bound_box]
    low=np.min(bbox,axis=0);high=np.max(bbox,axis=0);center=(low+high)/2;extent=max(high-low)
    bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,float(low[2]-.0005)))
    floor=bpy.context.object;floor.data.materials.append(material('studio_floor',(.24,.27,.26),.75))
    if focus is not None:center=np.asarray(focus[:3]);extent=focus[3]
    offset=np.array([1.25,-1.9,1.15] if focus is None else [.25,-2.4,.18]);a=math.radians(azimuth)
    offset=np.array([math.cos(a)*offset[0]-math.sin(a)*offset[1],math.sin(a)*offset[0]+math.cos(a)*offset[1],offset[2]])
    bpy.ops.object.camera_add(location=center+offset*extent)
    camera=bpy.context.object;camera.rotation_euler=(Vector(center)-camera.location).to_track_quat('-Z','Y').to_euler();camera.data.type='ORTHO';camera.data.ortho_scale=extent*1.65;camera.data.clip_start=.0001;camera.data.clip_end=100
    scene=bpy.context.scene;scene.camera=camera
    for position,power,size in [((-1,-1.5,2),80,1.7),((1.4,.4,1.7),100,1.4)]:
        bpy.ops.object.light_add(type='AREA',location=center+np.array(position)*extent);light=bpy.context.object;light.data.energy=power*extent**2;light.data.shape='DISK';light.data.size=size*extent;light.rotation_euler=(Vector(center)-light.location).to_track_quat('-Z','Y').to_euler()
    scene.render.engine='CYCLES';scene.cycles.samples=48;scene.cycles.use_denoising=True;scene.world.color=(.18,.18,.18)
    scene.render.resolution_x=1000;scene.render.resolution_y=1000;scene.render.resolution_percentage=100;scene.render.filepath=str(out/(name+'.png'))
    bpy.ops.render.render(write_still=True)
    for obj in set(bpy.context.scene.objects)-original_objects:bpy.data.objects.remove(obj,do_unlink=True)

BUILDERS={'bag':bag,'bin':bin,'dustpan':dustpan,'brush':brush,'cloth':cloth}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ASSETS/'models');parser.add_argument('--source-output',type=Path);parser.add_argument('--preview-output',type=Path);parser.add_argument('--asset',choices=BUILDERS)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []);args.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for name,build in BUILDERS.items():
        if args.asset and args.asset!=name:continue
        bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False);build()
        results.append(export_asset(name,args.output))
        if args.source_output:
            args.source_output.mkdir(parents=True,exist_ok=True);bpy.ops.wm.save_as_mainfile(filepath=str(args.source_output/(name+'.blend')))
        if args.preview_output:
            args.preview_output.mkdir(parents=True,exist_ok=True);preview(name,args.preview_output)
        print(json.dumps(results[-1]),flush=True)

if __name__=='__main__':
    # Import this module under its stable name for shared materials/helpers.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    sys.modules['build_products']=sys.modules[__name__]
    from household_products import BUILDERS as household
    BUILDERS.update(household)
    from sports_products import BUILDERS as sports
    BUILDERS.update(sports)
    main()
