"""Continuous product shells, independent of collision and inertial geometry."""
import math
import numpy as np
from .household_meshes import rounded_rectangle


def triangulate(polygon):
    p=np.asarray(polygon);remaining=list(range(len(p)));faces=[]
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    while len(remaining)>3:
        for j,b in enumerate(remaining):
            a,c=remaining[j-1],remaining[(j+1)%len(remaining)]
            if cross(p[b]-p[a],p[c]-p[b])<=1e-13:continue
            inside=False
            for k in remaining:
                if k in (a,b,c):continue
                if min(cross(p[b]-p[a],p[k]-p[a]),cross(p[c]-p[b],p[k]-p[b]),cross(p[a]-p[c],p[k]-p[c]))>=-1e-13:
                    inside=True;break
            if not inside:faces.append([a,b,c]);remaining.pop(j);break
        else:raise ValueError('Non-simple product outline')
    return faces+[remaining]


def union_outline(parts):
    """Boundary of touching/overlapping XY rectangles, with no internal seams."""
    xs=sorted(set(round(p.center[0]+s*p.size[0]/2,10) for p in parts for s in (-1,1)))
    ys=sorted(set(round(p.center[1]+s*p.size[1]/2,10) for p in parts for s in (-1,1)))
    cells=set()
    for i in range(len(xs)-1):
        for j in range(len(ys)-1):
            x,y=(xs[i]+xs[i+1])/2,(ys[j]+ys[j+1])/2
            if any(abs(x-p.center[0])<p.size[0]/2+1e-9 and abs(y-p.center[1])<p.size[1]/2+1e-9 for p in parts):cells.add((i,j))
    edges={}
    for i,j in cells:
        for neighbor,a,b in [((i,j-1),(xs[i],ys[j]),(xs[i+1],ys[j])),((i+1,j),(xs[i+1],ys[j]),(xs[i+1],ys[j+1])),((i,j+1),(xs[i+1],ys[j+1]),(xs[i],ys[j+1])),((i-1,j),(xs[i],ys[j+1]),(xs[i],ys[j]))]:
            if neighbor not in cells:edges[a]=b
    start=min(edges);outline=[start];cursor=edges[start]
    while cursor!=start:
        outline.append(cursor);cursor=edges[cursor]
        if len(outline)>len(edges):raise ValueError('Invalid outline')
    if len(outline)!=len(edges):raise ValueError('Disconnected product outline')
    keep=[]
    for i,p in enumerate(outline):
        a=np.array(p)-outline[i-1];b=np.array(outline[(i+1)%len(outline)])-p
        if abs(a[0]*b[1]-a[1]*b[0])>1e-12:keep.append(p)
    return np.array(keep)


def prism(surfaces,path,parts,material,tile=0,bevel=.0006):
    outline=union_outline(parts);low=min(p.center[2]-p.size[2]/2 for p in parts);high=max(p.center[2]+p.size[2]/2 for p in parts)
    points2=[]
    for i,v in enumerate(outline):
        before=outline[i-1]-v;after=outline[(i+1)%len(outline)]-v
        distance=min(bevel,np.linalg.norm(before)/4,np.linalg.norm(after)/4)
        a=v+before/np.linalg.norm(before)*distance;b=v+after/np.linalg.norm(after)*distance
        for t in np.linspace(0,1,7,endpoint=False):points2.append((1-t)**2*a+2*t*(1-t)*v+t*t*b)
    p=np.array(points2);n=len(p);points=[];faces=[];uv=[]
    edge=np.roll(p,-1,axis=0)-p;edge/=np.linalg.norm(edge,axis=1)[:,None]
    inward=np.column_stack([-edge[:,1],edge[:,0]])
    bisector=inward+np.roll(inward,1,axis=0)
    inset=p+bisector*(min(bevel*.15,(high-low)/4)/np.maximum(np.sum(bisector*inward,axis=1),1e-8))[:,None]
    span=np.maximum(np.ptp(p,axis=0),1e-8);origin=p.min(0)
    # Flat caps have separate vertices; the seamless side uses smooth corner normals.
    for z in (low,high):
        points.extend([(x,y,z) for x,y in inset]);uv.extend(((inset-origin)/span).tolist())
    cap=triangulate(inset)
    faces += [f[::-1] for f in cap]+[[i+n for i in f] for f in cap]
    offset=len(points)
    for ring,z in ((inset,low),(p,low+bevel),(p,high-bevel),(inset,high)):
        points.extend([(x,y,z) for x,y in ring]);uv.extend(((ring-origin)/span).tolist())
    for row in range(3):
        start=offset+row*n
        faces += [[start+i,start+(i+1)%n,start+n+(i+1)%n,start+n+i] for i in range(n)]
    return surfaces.mesh(path,points,faces,material,uv,tile)


def loft(surfaces,path,sections,material,tile=None,count=64,power=2.):
    """sections: z, center_x, center_y, half_x, half_y; rounded changing cross-sections."""
    points=[];faces=[];uv=[];z0,z1=sections[0][0],sections[-1][0]
    for z,x,y,rx,ry in sections:
        for j in range(count+1):
            a=2*math.pi*j/count;c,s=math.cos(a),math.sin(a)
            points.append((x+rx*np.sign(c)*abs(c)**(2/power),y+ry*np.sign(s)*abs(s)**(2/power),z));uv.append((j/count,(z-z0)/max(z1-z0,1e-8)))
    for i in range(len(sections)-1):
        for j in range(count):
            k=i*(count+1)+j;faces.append([k,k+1,k+count+2,k+count+1])
    # End caps are independent, with axial normals instead of radial pole normals.
    normals=np.zeros((len(points),3));pts=np.array(points)
    for f in faces:
        normal=np.cross(pts[f[1]]-pts[f[0]],pts[f[2]]-pts[f[0]])
        for k in f:normals[k]+=normal
    for i in range(len(sections)):
        a,b=i*(count+1),(i+1)*(count+1)-1;normal=normals[a]+normals[b];normals[a]=normal;normals[b]=normal
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
    normals=normals.tolist()
    for row,sign in [(0,-1),(len(sections)-1,1)]:
        start=len(points);z,x,y,rx,ry=sections[row];points.append((x,y,z));uv.append((.5,.5));normals.append((0,0,sign))
        ring=pts[row*(count+1):row*(count+1)+count]
        points.extend(ring.tolist());uv.extend(((ring[:,:2]-[x,y])/[2*rx,2*ry]+.5).tolist());normals.extend([(0,0,sign)]*count)
        for j in range(count):
            f=[start,start+1+j,start+1+(j+1)%count];faces.append(f if sign>0 else f[::-1])
    return surfaces.mesh(path,points,faces,material,uv,tile,normals)


def open_box(surfaces,path,size,height,thickness,material,tile=None,radius=.005,front=True,floor=None):
    """One continuous rounded shell including floor; open interior stays empty."""
    x,y=size;radius=min(radius,x/8,y/8);floor=thickness if floor is None else floor
    outer=np.array(rounded_rectangle(x/2,y/2,radius,0)[:-1]);inner=np.array(rounded_rectangle(x/2-thickness,y/2-thickness,max(radius-thickness,.0005),0)[:-1])
    n=len(outer);points=[];faces=[];uv=[]
    for ring,z in [(outer,0),(outer,height),(inner,height),(inner,floor)]:
        for u,v,_ in ring:
            points.append((u,v,z))
            across=v/y if abs(u)/x>abs(v)/y else u/x
            uv.append((across+.5,z/max(height,1e-8)))
    for row in range(3):
        for i in range(n):
            j=(i+1)%n
            # Pan opening: remove its front wall; retain the floor below.
            if not front and (outer[i,1]+outer[j,1])/2 < -y/2+radius:continue
            faces.append([row*n+i,row*n+j,(row+1)*n+j,(row+1)*n+i])
    if not front:
        cut=[(outer[i,1]+outer[(i+1)%n,1])/2 < -y/2+radius for i in range(n)]
        for i in range(n):
            if cut[i]!=cut[i-1]:faces.append([i,n+i,2*n+i,3*n+i])
    # Triangulate horizontal floor with planar UV, separate cap normals.
    start=len(points);points.extend([(u,v,floor) for u,v,_ in inner]);uv.extend([(u/x+.5,v/y+.5) for u,v,_ in inner]);faces.extend([[start+i for i in f] for f in triangulate(inner[:,:2])])
    start=len(points);points.extend([(u,v,0) for u,v,_ in outer]);uv.extend([(u/x+.5,v/y+.5) for u,v,_ in outer]);faces.extend([[start+i for i in f[::-1]] for f in triangulate(outer[:,:2])])
    return surfaces.mesh(path,points,faces,material,uv,tile)
