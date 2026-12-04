"""Folded, handle-free SOS sack. Each paper facet carries load through its creases."""
import math

import numpy as np

from .geometry import Body, Part, box_gap, obbs, rotation

PAPER = (.56,.33,.15)
WIDTH, DEPTH, HEIGHT = .146,.105,.184
THICKNESS = .0012


def basis(x,y,z):
    """Quaternion for a local frame whose columns are x, y and z."""
    m=np.column_stack((x,y,z))
    # Select the largest quaternion component for a well-conditioned conversion.
    diag=m.diagonal()
    values=np.r_[1+diag.sum(),1+2*diag-diag.sum()]
    i=int(values.argmax());q=np.empty(4);q[i]=.5*math.sqrt(values[i])
    if i==0:
        q[1:]=np.array([m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1]])/(4*q[0])
    else:
        a=i-1;b=(a+1)%3;c=(a+2)%3
        q[0]=(m[c,b]-m[b,c])/(4*q[i])
        q[b+1]=(m[b,a]+m[a,b])/(4*q[i])
        q[c+1]=(m[c,a]+m[a,c])/(4*q[i])
    return tuple(float(v) for v in q)


def ring(z,depth,gusset):
    w,d=WIDTH/2,depth/2
    return np.array([[-w,-d,z],[0,-d-.0006,z+.001],[w,-d,z],
                     [w-gusset,0,z+.0015],[w,d,z],[0,d+.0006,z+.002],
                     [-w,d,z],[-w+gusset,0,z+.0008]])


def build_sack():
    base=np.array([.02,-.30,.001])
    bottom=Body('bag',[Part('box',(WIDTH,DEPTH,.002),(0,0,.001))],tuple(base),
                density=480,friction=.76,color=PAPER,role='container')
    levels=[ring(.002,DEPTH,0.),ring(.091,.083,.017),ring(HEIGHT,.030,.043)]
    bodies=[bottom];joints=[];facets={};edges={};rim={};rim_edges={};vertex_strips={}
    verts=np.concatenate(levels)
    for level in range(2):
        for side in range(8):
            a=8*level+side;b=8*level+(side+1)%8
            lo,hi=((a,b,b+8),(a,b+8,a+8)) if side%2==0 else ((a,b,a+8),(b,b+8,a+8))
            for j,ids in enumerate((lo,hi)):
                name=f'paper_{level}_{side}_{j}'
                tri=verts[list(ids)]
                # Collision strips tile the triangle, including its lip. Native
                # contact uses these same moving panels that the cameras see.
                center=tri.mean(0);local=tri-center
                p,q,r=local
                x=q-p;x=x/np.linalg.norm(x)
                n=np.cross(x,r-p);n/=np.linalg.norm(n)
                y=np.cross(n,x);orient=basis(x,y,n)
                parts=[]
                for m in range(6):
                    v=(m+.5)/6
                    left=p*(1-v)+r*v;right=q*(1-v)+r*v
                    span=np.linalg.norm(right-left)
                    parts.append(Part('box',(max(.0008,span-.0005),float((r-p)@y)/6,THICKNESS),
                                      tuple((left+right)/2),orient))
                body=Body(name,parts,tuple(base+center),density=125.,friction=.75,role='paper',color=PAPER)
                bodies.append(body)
                facets[name]=local.tolist()
                # The first collision strip spans p--q; the last ends at r.
                for vertex,strip in zip(ids,(0,0,len(parts)-1)):
                    vertex_strips.setdefault(vertex,[]).append((name,strip))
                for k,l in zip(ids,(*ids[1:],ids[0])):
                    edge=tuple(sorted((k,l)))
                    edges.setdefault(edge,[]).append((name,center))
                    if min(edge)>=16:
                        rim_edges[name]=[(verts[idx]-center).tolist() for idx in edge]
                        # Each node follows the panel spanning its outgoing edge.
                        idx=16+side
                        rim[side]=(name,(verts[idx]-center).tolist())
    for (a,b),owners in edges.items():
        if a>=16 and b>=16:continue
        if len(owners)==1:
            if b>=8:raise ValueError('Unpaired paper seam')
            owners.append(('bag',np.zeros(3)))
        (child,cc),(parent,pc)=owners
        edge=verts[b]-verts[a];x=edge/np.linalg.norm(edge)
        aux=np.eye(3)[np.argmin(np.abs(x))]
        z=np.cross(x,aux);z/=np.linalg.norm(z)
        mid=(verts[a]+verts[b])/2
        joints.append(dict(name=f'crease_{a}_{b}',parent=parent,body=child,axis='X',
                           parent_anchor=(mid-pc).tolist(),local_anchor=(mid-cc).tolist(),
                           frame_q=basis(x,np.cross(z,x),z),limits_deg=[-100.,100.],
                           rest_deg=0.,spring_Nm_per_rad=.072 if b<8 else .0264))
    # At a common crease vertex the rectangular tips can initially occupy the
    # same material. Let that shared corner rest without repelling itself.
    bonded={frozenset((j['body'],j['parent'])) for j in joints}
    boxes={b.name:obbs(b) for b in bodies}
    overlaps=set()
    for strips in vertex_strips.values():
        for i,(a,u) in enumerate(strips):
            for b,v in strips[i+1:]:
                if frozenset((a,b)) not in bonded and box_gap(boxes[a][u],boxes[b][v])<=0.:
                    overlaps.add(tuple(sorted((f'{a}/shape_{u}',f'{b}/shape_{v}'))))
    return bodies,joints,dict(bag_inner_xy_m=[WIDTH-.002,DEPTH-.002],bag_floor_m=.002,
        bag_rim_m=HEIGHT,minimum_open_gap_m=.043,passive_damping_Nms_per_rad=.000028,
        crease_material='elastic-plastic-fold-v1',crease_yield_angle_deg=15.,crease_target_resolution_deg=.015,
        shared_corner_collision_pairs=sorted(overlaps),
        paper_facets=facets,rim_edges=rim_edges,rim_nodes=[rim[k] for k in range(8)],
        entry_protocol='native-paper-center-through-mouth-v2',
        lift_contact_protocol='pinched-rim-clear-of-cargo-v2')


def mouth(scene,frame):
    """Eight points on the live rim, in a frame fixed to the folded bag bottom."""
    bag=frame.poses['bag'];to_bag=rotation(bag[3:])
    nodes=[]
    for name,point in scene.parameters['rim_nodes']:
        pose=frame.poses[name]
        nodes.append((np.asarray(pose[:3])+rotation(pose[3:])@point-bag[:3])@to_bag)
    return np.array(nodes)


def opening_depth(rim,width):
    x,y=rim[:,:2].T
    return abs(float(x@np.roll(y,-1)-y@np.roll(x,-1)))/(2*width)


def within_mouth(xy,polygon):
    """Even-odd containment, including the concave side gussets."""
    inside=np.zeros(len(xy),dtype=bool)
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        if abs(b[1]-a[1])<1e-12:continue
        inside ^= ((a[1]>xy[:,1])!=(b[1]>xy[:,1])) & (
            xy[:,0]<(b[0]-a[0])*(xy[:,1]-a[1])/(b[1]-a[1])+a[0])
    return bool(inside.all())


# Collision strips and the ideal paper midsurface can differ near a crease.
# Permit surface contact, but never accept a centre outside the closed shell.
CONTACT_SLOP = .002


def _clips_solid(triangles, planes, limits):
    """Clip only candidate triangles to the interior of the convex primitive."""
    distances = triangles @ planes.T - limits
    candidates = np.flatnonzero(~np.any(distances.min(axis=1) >= 0., axis=1))
    for index in candidates:
        polygon = triangles[index]
        for plane_index in np.flatnonzero(distances[index].max(axis=0) >= 0.):
            signed = polygon @ planes[plane_index] - limits[plane_index]
            previous = np.roll(polygon, 1, axis=0)
            before = np.roll(signed, 1)
            updated = []
            for a, b, da, db in zip(previous, polygon, before, signed):
                if (da < 0) != (db < 0):
                    updated.append(a + da / (da - db) * (b - a))
                if db < 0:
                    updated.append(b)
            if not updated:
                break
            polygon = np.asarray(updated)
        else:
            return True
    return False


def _touches_sphere(triangles, radius):
    """Closest point to the origin lies on a triangle edge or its face."""
    edges = np.roll(triangles, -1, axis=1) - triangles
    projection = np.einsum('tvi,tvi->tv', -triangles, edges)
    length_sq = np.einsum('tvi,tvi->tv', edges, edges)
    edge_points = triangles + np.clip(projection / np.maximum(length_sq, 1e-20), 0, 1)[:,:,None] * edges
    if np.any(np.einsum('tvi,tvi->tv', edge_points, edge_points) < radius**2):
        return True
    normal = np.cross(edges[:,0], edges[:,1])
    normal_sq = np.einsum('ti,ti->t', normal, normal)
    plane_dist = np.einsum('ti,ti->t', triangles[:,0], normal)
    close = (normal_sq > 1e-20) & (plane_dist**2 < radius**2 * normal_sq)
    oriented = np.cross(edges[close], -triangles[close])
    return bool(np.any(np.all(np.einsum('tvi,ti->tv', oriented, normal[close]) >= -1e-13, axis=1)))


class SackInterior:
    """A closed triangle mesh reconstructed from the live linked paper panels."""
    def __init__(self, scene):
        self.bodies = scene.mapping()
        facets = scene.parameters['paper_facets']
        self.names = tuple(facets)
        self.local = np.array([facets[n] for n in self.names])
        rest = self.local + np.array([self.bodies[n].position for n in self.names])[:,None,:]
        # Paired panels share a crease. Average their two estimates of each vertex
        # so small PhysX joint errors cannot introduce holes in the containment test.
        _, ids = np.unique(rest.reshape(-1,3).round(7), axis=0, return_inverse=True)
        self.ids = ids.reshape(-1)
        self.faces = self.ids.reshape(-1,3)
        self.counts = np.bincount(self.ids)
        self.rim = []
        for owner, point in scene.parameters['rim_nodes']:
            face = self.names.index(owner)
            self.rim.append(self.faces[face,np.linalg.norm(self.local[face]-point,axis=1).argmin()])
        self.grip_edges={}
        for name,face,local in zip(self.names,self.faces,self.local):
            top=local[np.isin(face,self.rim)]
            if len(top):self.grip_edges[name]=top
        self.base = [self.faces[self.names.index(f'paper_0_{i}_0'),0] for i in range(8)]
        self.planes={}
        box_planes=np.vstack((np.eye(3),-np.eye(3)))
        angles=np.arange(32)*2*np.pi/32
        cylinder_planes=np.vstack((np.column_stack((np.cos(angles),np.sin(angles),np.zeros(32))),box_planes[[2,5]]))
        for name in scene.parameters['items']:
            for i, part in enumerate(self.bodies[name].parts):
                if part.kind=='box':
                    self.planes[name,i]=(box_planes,np.tile(part.half(),2))
                elif part.kind=='cylinder':
                    # Circumscribed 32-gon: <0.12 mm radial excess on the 24 mm can.
                    r,h=part.size
                    self.planes[name,i]=(cylinder_planes,np.r_[np.full(32,r),h/2,h/2])

    def paper(self, frame):
        """Actual panel midplanes before crease vertices are welded for containment."""
        poses=np.array([frame.poses[n] for n in self.names])
        q=poses[:,None,4:]
        cross=2*np.cross(q,self.local)
        return self.local+poses[:,None,:3]+poses[:,None,3:4]*cross+np.cross(q,cross)

    def surface(self, frame, paper=None):
        vertices=(self.paper(frame) if paper is None else paper).reshape(-1,3)
        points=np.column_stack([np.bincount(self.ids,weights=c)/self.counts for c in vertices.T])
        triangles=[points[self.faces]]
        for indices in (self.rim,self.base[::-1]):
            loop=points[indices]
            triangles.append(np.stack((np.broadcast_to(loop.mean(axis=0),loop.shape),loop,np.roll(loop,-1,axis=0)),axis=1))
        return np.concatenate(triangles)

    def mouth_crossed(self, previous, frame, name, lid):
        """The body centre travels from above to below a finite moving cap triangle."""
        cap=self.surface(previous)[len(self.faces):len(self.faces)+len(self.rim)]
        before=cap-np.asarray(previous.poses[name][:3])
        after=lid-np.asarray(frame.poses[name][:3])
        def side(tri):
            return np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*(-tri[:,0]),axis=1)
        mask=(side(before)>0)&(side(after)<=0)
        for start,end in zip(before[mask],after[mask]):
            low,high=0.,1.
            for _ in range(16):
                mid=(low+high)/2
                a,b,c=start+(end-start)*mid
                if np.dot(np.cross(b-a,c-a),-a)>0:low=mid
                else:high=mid
            normal=np.cross(b-a,c-a)
            if all(np.dot(np.cross(q-p,-p),normal)>=-1e-16 for p,q in ((a,b),(b,c),(c,a))):
                return True
        return False

    @staticmethod
    def _encloses_origin(triangles):
        u,v,w=triangles.transpose(1,0,2)
        lengths=np.linalg.norm(triangles,axis=2)
        a,b,c=lengths.T
        numer=np.einsum('ti,ti->t',u,np.cross(v,w))
        denom=a*b*c+np.einsum('ti,ti->t',u,v)*c+np.einsum('ti,ti->t',v,w)*a+np.einsum('ti,ti->t',w,u)*b
        # An oriented closed surface subtends 4π steradians inside and zero outside.
        return bool(abs(np.arctan2(numer,denom).sum())>=np.pi)

    def contains(self, triangles, frame, name):
        pose=frame.poses[name]
        body_local=(triangles-pose[:3])@rotation(pose[3:])
        return self._encloses_origin(body_local) and not self._intersects_body(body_local,name)

    def fully_outside(self, shell, paper, frame, name):
        """Prove every primitive is exterior and clear of the moving paper and caps."""
        pose=frame.poses[name]
        basis=rotation(pose[3:])
        local_shell=(shell-pose[:3])@basis
        if any(self._encloses_origin(local_shell-part.center) for part in self.bodies[name].parts):
            return False
        local_paper=(paper-pose[:3])@basis
        # At a crease the real facets and their welded closure can disagree.
        # Both must clear the expanded item before revoking its last legal entry.
        return not self._intersects_body(np.concatenate((local_shell,local_paper)),name,padding=CONTACT_SLOP)

    def intersects(self, triangles, frame, name):
        """Test the live paper or the virtual opening against the item's actual primitives."""
        pose=frame.poses[name]
        return self._intersects_body((triangles-pose[:3])@rotation(pose[3:]),name)

    def _intersects_body(self, body_local, name, padding=-CONTACT_SLOP):
        for i,part in enumerate(self.bodies[name].parts):
            local=(body_local-part.center)@rotation(part.q)
            if part.kind=='sphere':
                if _touches_sphere(local,part.size[0]+padding):
                    return True
            else:
                planes,limits=self.planes[name,i]
                if _clips_solid(local,planes,limits+padding):
                    return True
        return False


def dress(stage,scene,surfaces):
    from pathlib import Path
    import os
    from pxr import Sdf,UsdShade
    from .appearance import pbr,ASSETS
    from .model_assets import remove_display_geometry
    paper=pbr(stage,'/World/KraftPaper',PAPER,roughness=.88)
    shader=UsdShade.Shader.Get(stage,'/World/KraftPaper/Surface')
    surfaces.texture(paper,'pbr/kraft_diff.jpg')
    shader.GetInput('diffuse_texture').GetAttr().SetMetadata('colorSpace','sRGB')
    normal_input=shader.CreateInput('normalmap_texture',Sdf.ValueTypeNames.Asset)
    normal_input.Set(Sdf.AssetPath(os.path.relpath(ASSETS/'pbr/pressed_pulp_nor_gl.png',Path(stage.GetRootLayer().realPath).parent)))
    normal_input.GetAttr().SetMetadata('colorSpace','raw')
    shader.CreateInput('bump_factor',Sdf.ValueTypeNames.Float).Set(.85)
    shader.CreateInput('round_edges_radius',Sdf.ValueTypeNames.Float).Set(0.)
    remove_display_geometry(stage,'bag')
    surfaces.rounded_box('/World/bag/rebuilt/bottom',(0,0,.001),(WIDTH,DEPTH,.002),.0007,paper)
    offsets={n:np.subtract(body.position,scene.mapping()['bag'].position)
             for n,body in scene.mapping().items() if body.role=='paper'}
    for name,vertices in scene.parameters['paper_facets'].items():
        remove_display_geometry(stage,name)
        a,b,c=np.array(vertices);normal=np.cross(b-a,c-a);normal/=np.linalg.norm(normal)
        points=[];uv=[];faces=[];rows=[];steps=25
        for j in range(steps+1):
            row=[]
            for k in range(steps+1-j):
                v=j/steps;u=k/steps;w=1-v-u
                xyz=w*a+u*b+v*c;absolute=xyz+offsets[name]
                # A continuous small serration across every exposed top edge.
                x,y,z=absolute
                top=np.clip((z-HEIGHT+.055)/.055,0.,1.)
                phase=125*x+83*y
                xyz[2]+=top**2*(.0018*math.sin(phase)+.0012*math.sin(2.3*phase))
                if z>HEIGHT-.001:
                    xyz[2]-=.0009*(.5+.5*math.cos((x+y)*2600))
                wrinkle=.0024*math.sin(19*u+7*v)*math.sin(5*u-9*v)*max(0.,27*u*v*w)
                # Pressing the top of a paper sack leaves shallow creases that
                # run across the linked panels and terminate below the mouth.
                wrinkle+=top*.0018*math.sin(phase+z*37)*math.sin(1.6*phase-z*21)
                row.append(len(points));points.append(xyz+normal*wrinkle)
                uv.append((absolute[0]/.09+absolute[1]/.1,absolute[2]/.1))
            rows.append(row)
        for j in range(steps):
            for k in range(steps-j):
                faces.append([rows[j][k],rows[j][k+1],rows[j+1][k]])
                if k+1<len(rows[j+1]):faces.append([rows[j][k+1],rows[j+1][k+1],rows[j+1][k]])
        surfaces.mesh('/World/'+name+'/rebuilt/sheet',points,faces,paper,uv)
