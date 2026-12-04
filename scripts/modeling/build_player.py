"""Build an original voxel footballer with a rigid physical kicking boot.

Blender --background --factory-startup --python scripts/modeling/build_player.py
The two baked assets attach directly to the static figure and physical launcher.
"""
from pathlib import Path
import json
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_products import material,mesh,export_asset,preview,ASSETS
from agentbenchmark.dynamic_scenes import build

LOCAL=ASSETS.parents[1]/'outputs/modeling'
OUT=ASSETS/'models'
for obj in list(bpy.data.objects):bpy.data.objects.remove(obj,do_unlink=True)
body=[];leg=[]
skin=material('voxel_skin',(.57,.34,.21),.70)
skin_light=material('voxel_skin_highlight',(.67,.43,.28),.72)
skin_shadow=material('voxel_skin_shadow',(.44,.23,.13),.72)
red=material('voxel_jersey_red',(.6105,.0123,.0242),.78)
red_shadow=material('voxel_jersey_seam',(.31,.008,.013),.79)
white=material('kit_white',(.84,.84,.79),.78)
black=material('boot_leather',(.012,.018,.016),.50)
sock=material('voxel_knitted_sock',(.012,.018,.016),.83)
sole=material('voxel_sole_trim',(.07,.085,.08),.65)
hair=material('voxel_dark_hair',(.022,.013,.009),.82)
hair_light=material('voxel_hair_highlight',(.047,.029,.018),.80)
eye=material('voxel_eye_white',(.92,.91,.85),.55)
pupil=material('voxel_eye_brown',(.026,.014,.007),.54)
mouth=material('voxel_smile',(.23,.075,.042),.72)


def cuboid(name,center,size,mat,group=body):
    # Flat normals and exact planar faces preserve the intentionally blocky form.
    x,y,z=center;a,b,c=[s/2 for s in size]
    p=[(x+dx*a,y+dy*b,z+dz*c) for dx,dy,dz in
       [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
        (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    f=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    obj=mesh(name,p,f,mat)
    for face in obj.data.polygons:face.use_smooth=False
    group.append(obj)
    return obj


# Same hip origin and actual box-shaped boot as the task's physical launcher.
scene=build('goalkeeper');parts=scene.mapping()
cx=-.019
cuboid('square_head',(cx,0,.090),(.054,.048,.054),skin)
cuboid('red_shirt',(cx,0,.0325),(.066,.034,.061),red)
cuboid('white_shorts_waist',(cx,0,.0015),(.066,.034,.009),white)
for side,x in [('left',-.064),('right',.026)]:
    cuboid(side+'_short_sleeve',(x,0,.043),(.024,.030,.028),red)
    cuboid(side+'_bare_arm',(x,0,.007),(.022,.028,.044),skin)
    cuboid(side+'_sleeve_hem',(x,0,.0295),(.0242,.0302,.003),red_shadow)
    # One small skin-color square on the knuckle face adds a pixel highlight.
    cuboid(side+'_knuckles',(x,-.0141,-.008),(.012,.0002,.006),skin_light)
for group,x,label,bottom in [(body,-.038,'support',-.097),(leg,0.,'kick',-.084)]:
    cuboid(label+'_shorts',(x,0,-.011),(.028,.032,.025),white,group)
    cuboid(label+'_knee',(x,0,-.035),(.026,.029,.023),skin,group)
    cuboid(label+'_sock',(x,0,(bottom-.0465)/2),(.027,.030,-.0465-bottom),sock,group)
    cuboid(label+'_sock_band',(x,0,-.049),(.0272,.0302,.005),white,group)
    contact=parts['launcher' if group is leg else 'launcher_player'].parts[1 if group is leg else 3]
    cuboid(label+'_block_boot',contact.center,contact.size,black,group)
    bx,by,bz=contact.center;bw,bd,bh=contact.size
    # Flush pixel patches leave the toe and sole at the exact contact envelope.
    for row in range(3):
        cuboid(label+'_lace_'+str(row),(bx,by-bd*.12+row*bd*.12,bz+bh/2+.00010),
               (bw*.55,.0018,.0002),white,group)
    cuboid(label+'_toe_trim',(bx,by-bd/2-.00005,bz-bh*.22),(bw*.78,.0001,.002),sole,group)

# Boundary faces of a voxel union: no overlapping cube faces or dark seams.
hair_cells={(i,j,4) for i in range(8) for j in range(8)}
hair_cells.update((i,j,k) for i in range(8) for j in range(8) for k in range(1,4)
                  if i in (0,7) or j==7)
hair_cells.update((i,0,3) for i in (0,1,5,6,7))
hair_cells.update((i,j,5) for i in range(1,7) for j in range(1,4))
hair_cells.update((i,j,6) for i in range(2,5) for j in range(1,3))
directions=[((-1,0,0),[(0,0,0),(0,0,1),(0,1,1),(0,1,0)]),
            ((1,0,0),[(1,0,0),(1,1,0),(1,1,1),(1,0,1)]),
            ((0,-1,0),[(0,0,0),(1,0,0),(1,0,1),(0,0,1)]),
            ((0,1,0),[(0,1,0),(0,1,1),(1,1,1),(1,1,0)]),
            ((0,0,-1),[(0,0,0),(0,1,0),(1,1,0),(1,0,0)]),
            ((0,0,1),[(0,0,1),(1,0,1),(1,1,1),(0,1,1)])]
for tone,mat in [(0,hair),(1,hair_light)]:
    points=[];faces=[]
    for i,j,k in sorted(hair_cells):
        if int(k>=5 and i in (2,3,4))!=tone:continue
        for (di,dj,dk),corners in directions:
            if (i+di,j+dj,k+dk) in hair_cells:continue
            offset=len(points)
            points.extend((cx-.028+(i+x)*.007,-.026+(j+y)*.0065,.090+(k+z)*.006) for x,y,z in corners)
            faces.append(tuple(range(offset,offset+4)))
    obj=mesh('joined_voxel_hair_'+str(tone),points,faces,mat)
    for face in obj.data.polygons:face.use_smooth=False
    body.append(obj)
# Friendly square eyes, eyebrows, a small nose and a three-pixel smile.
for side in [-1,1]:
    ex=cx+side*.013
    cuboid('eye_white_'+str(side),(ex,-.02415,.094),(.012,.0003,.008),eye)
    cuboid('pupil_'+str(side),(ex-side*.0015,-.02435,.0935),(.005,.0004,.007),pupil)
    cuboid('brow_'+str(side),(ex,-.02425,.1015),(.013,.0005,.0025),hair)
cuboid('nose_pixel',(cx,-.025,.0865),(.005,.002,.005),skin_light)
cuboid('smile_middle',(cx,-.02415,.077),(.010,.0003,.0025),mouth)
for side in [-1,1]:
    cuboid('smile_corner_'+str(side),(cx+side*.00625,-.02415,.079),(.0025,.0003,.004),mouth)
    cuboid('cheek_'+str(side),(cx+side*.020,-.02410,.083),(.004,.0002,.003),skin_shadow)

# The established 2007-08 front and Ronaldo 7 back prints use planar UVs.
for side,tag in [(-1,'front'),(1,'back')]:
    mat=material('manutd_'+tag,(1,1,1),.78)
    spec=json.loads(mat['spec']);spec['image']='ronaldo_manutd_'+tag+'.png';mat['spec']=json.dumps(spec)
    node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=bpy.data.images.load(str(ASSETS/spec['image']))
    mat.node_tree.links.new(node.outputs['Color'],mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
    p=[(cx-.033,side*.0171,.002),(cx+.033,side*.0171,.002),
       (cx+.033,side*.0171,.063),(cx-.033,side*.0171,.063)]
    uv=[(0,0),(1,0),(1,1),(0,1)] if side<0 else [(1,0),(0,0),(0,1),(1,1)]
    obj=mesh('shirt_print_'+tag,p,[(0,1,2,3)] if side<0 else [(3,2,1,0)],mat,uv)
    for face in obj.data.polygons:face.use_smooth=False
    body.append(obj)

OUT.mkdir(exist_ok=True)
for name,objects in [('football_player',body),('football_kicking_leg',leg)]:
    print(export_asset(name,OUT,objects),flush=True)
(LOCAL/'editable').mkdir(parents=True,exist_ok=True)
(LOCAL/'previews').mkdir(parents=True,exist_ok=True)
# The editable source includes a keyed rigid kick around the same hip origin.
pivot=bpy.data.objects.new('Kick_hip',None);bpy.context.collection.objects.link(pivot)
for obj in leg:obj.parent=pivot
for frame,angle in [(1,.48),(12,-.62),(24,.48)]:
    pivot.rotation_euler[0]=angle;pivot.keyframe_insert(data_path='rotation_euler',frame=frame)
bpy.context.scene.frame_start=1;bpy.context.scene.frame_end=24
bpy.context.scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(LOCAL/'editable/football_player.blend'))
preview('football_player',LOCAL/'previews')
preview('player_face_front',LOCAL/'previews',focus=(cx,-.004,.092,.045))
preview('player_face_profile',LOCAL/'previews',focus=(cx,-.004,.092,.045),azimuth=70)
preview('player_back',LOCAL/'previews',azimuth=180)
