"""Read-only X5 mesh/URDF screening. Not a motion planner or grasp-success claim."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .geometry import obbs, rotation, quat
from .scenes import ROOT,build

URDF=ROOT/'foundation/RoboDojo/Assets/Robots/x5/X5A.urdf'


def meshes():
    from scipy.spatial.transform import Rotation
    tree=ET.parse(URDF);result={};sources={}
    for name in ('link6','link7','link8'):
        pts=[]
        for c in tree.find(f"link[@name='{name}']").findall('collision'):
            mesh=c.find('geometry/mesh');path=URDF.parent/mesh.get('filename');data=path.read_bytes()
            n=int.from_bytes(data[80:84],'little')
            if len(data)!=84+50*n: raise ValueError('Expected binary STL')
            arr=np.frombuffer(data,dtype=np.dtype([('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')]),offset=84)
            v=np.unique(arr['v'].reshape(-1,3),axis=0).astype(float)
            v*=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            o=c.find('origin')
            if o is not None:
                R=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
                v=v@R.T+np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            if name!='link6':
                j=tree.find(f"joint[@name='joint{7 if name=='link7' else 8}']")
                o=j.find('origin');v+=np.fromstring(o.get('xyz'),sep=' ')
            pts.append(v);sources[str(path.relative_to(ROOT))]=hashlib.sha256(data).hexdigest()
        result[name]=np.concatenate(pts)
    return result,sources


def gripper_points(points,tcp,opening,rot=None):
    # Local +X points down; +Y is closing direction, +Z along block length.
    R=np.array([[0,0,1],[0,1,0],[-1,0,0]]) if rot is None else rot
    result={}
    for n,p in points.items():
        p=p.copy()
        if n=='link7':p[:,1]+=opening
        if n=='link8':p[:,1]-=opening
        result[n]=(p-np.array([.145,0,0]))@R.T+tcp
    return result


def hull_box_clear(points,box):
    from scipy.spatial import ConvexHull
    h=ConvexHull(points);c,R,half=box
    axes=np.concatenate((h.equations[:,:3],R.T))
    proj=points@axes.T;center=axes@c;radius=np.abs(axes@R)@half
    # A positive result certifies separation. Otherwise inconclusive, not definite penetration.
    return float(np.maximum(proj.min(0)-center-radius,center-radius-proj.max(0)).max())


def screen_case(scene,target_name,poses,tcp,width,rot=None):
    points,sources=meshes();half_gap=(points['link7'][:,1].min()-points['link8'][:,1].max())/2
    closed=(width/2-half_gap)
    if not 0<=closed<=.044: return {'status':'width_outside_joint_limits','width_m':width}
    maximum=.044
    obstacles=[b for b in scene.bodies if b.name!=target_name]
    minimum=float('inf');worst=None
    # Fixed-pose opening sweep, then 50 mm vertical withdrawal. No arm trajectory claimed.
    samples=[(np.asarray(tcp),o) for o in np.linspace(closed,maximum,12)]
    samples += [(np.asarray(tcp)+[0,0,h],maximum) for h in np.linspace(0,.05,12)]
    for position,opening in samples:
        links=gripper_points(points,position,opening,rot)
        for b in obstacles:
            for box in obbs(b,poses.get(b.name)):
                for n,pts in links.items():
                    gap=hull_box_clear(pts,box)
                    if gap<minimum:minimum=gap;worst={'robot_link':n,'object':b.name}
    return {'status':'separation_certified' if minimum>.001 else 'clearance_not_certified',
            'minimum_separating_axis_gap_m':minimum,'worst_pair':worst,'tcp_tabletop_m':list(tcp),
            'closed_finger_joint_m':float(closed),'maximum_opening_joint_m':maximum,
            'scope':'sampled gripper opening and vertical withdrawal; target excluded; convex-enclosure separation',
            'not_checked':['full_arm_collisions','approach_path','closed_grasp_contacts','friction','force','rotation_during_pickup'],
            'mesh_sha256':sources}


def report():
    s=build('cantilever');wood=s.mapping()['wood_00'];board=s.mapping()['start_board']
    pos=[-.14,board.position[1],.035]
    # Pose is body COM. TCP is 17 mm above support, leaving finger tips above support.
    poses={wood.name:[*pos,1,0,0,0]}
    cases={'cantilever_place_first':screen_case(s,wood.name,poses,[-.14,board.position[1],.025+.017],.04)}
    s=build('domino');n=s.parameters['initially_fallen'][0];p=s.mapping()[n].position
    upright=s.parameters['intact_poses'][n]
    rot=rotation(upright[3:])@np.array([[0,0,1],[0,1,0],[-1,0,0]])
    cases['domino_fallen_pickup']=screen_case(s,n,{},[p[0],p[1],.017],.03,rot)
    cases['domino_upright_release']=screen_case(s,n,{n:upright},[upright[0],upright[1],.06-.005],.03,rot)
    points,sources=meshes()
    gap=(points['link7'][:,1].min()-points['link8'][:,1].max())
    return {'source':'X5A.urdf collision STL meshes','urdf_sha256':hashlib.sha256(URDF.read_bytes()).hexdigest(),
            'max_enclosing_finger_gap_m':float(gap+2*.044),'tip_below_tcp_m':float(points['link7'][:,0].max()-.145),
            'cases':cases,'native_motion_validated':False,
            'warning':'URDF mesh enclosures differ from native cooked colliders; sample checks are not continuous collision proof'}
