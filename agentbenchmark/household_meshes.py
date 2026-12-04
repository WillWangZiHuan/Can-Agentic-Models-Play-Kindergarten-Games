"""Small visual mesh helpers; these meshes never add collision or mass."""
import math
import os
from pathlib import Path
import numpy as np


class Surfaces:
    def __init__(self, stage):
        self.stage = stage

    def texture(self, material, filename, opacity=False):
        from pxr import Sdf, UsdShade
        from .appearance import ASSETS
        shader = UsdShade.Shader(self.stage.GetPrimAtPath(str(material.GetPath())+'/Surface'))
        parent = Path(self.stage.GetRootLayer().realPath).parent
        shader.CreateInput('diffuse_texture', Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.relpath(ASSETS/filename, parent)))
        shader.CreateInput('project_uvw', Sdf.ValueTypeNames.Bool).Set(False)
        if opacity:
            shader.CreateInput('enable_opacity',Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput('enable_opacity_texture',Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput('opacity_texture',Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(os.path.relpath(ASSETS/filename,parent)))
            shader.CreateInput('opacity_mode',Sdf.ValueTypeNames.Int).Set(0)  # MDL base::mono_alpha
            shader.CreateInput('opacity_constant',Sdf.ValueTypeNames.Float).Set(.65)
            shader.CreateInput('opacity_threshold',Sdf.ValueTypeNames.Float).Set(0.)

    def mesh(self, path, points, faces, material, uv=None, tile=None, normals=None):
        from pxr import Sdf, UsdGeom, UsdShade
        points = np.asarray(points, dtype=float)
        geometry = UsdGeom.Mesh.Define(self.stage, path)
        geometry.CreatePointsAttr(points.tolist())
        geometry.CreateFaceVertexCountsAttr([len(f) for f in faces])
        geometry.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        geometry.CreateSubdivisionSchemeAttr('none')
        geometry.CreateDoubleSidedAttr(True)
        if normals is None:
            normals = np.zeros_like(points)
            for face in faces:
                normal = np.cross(points[face[1]]-points[face[0]], points[face[2]]-points[face[0]])
                for index in face:
                    normals[index] += normal
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        geometry.CreateNormalsAttr(np.asarray(normals).tolist())
        geometry.SetNormalsInterpolation('vertex')
        if uv is not None:
            uv = np.asarray(uv, dtype=float)
            if tile is not None:
                # Half-texel padding prevents neighboring atlas material bleeding.
                origin = np.array([(tile % 2)*.5, .5 if tile < 2 else 0.])
                uv = origin + .002 + uv*.496
            UsdGeom.PrimvarsAPI(geometry).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                       UsdGeom.Tokens.vertex).Set(uv.tolist())
        UsdShade.MaterialBindingAPI.Apply(geometry.GetPrim()).Bind(material)
        return geometry

    def rounded_box(self, path, center, size, radius, material, tile=None):
        half = np.asarray(size)/2
        radius = min(radius, float(half.min())*.95)
        inner = half-radius
        def samples(h):
            return np.unique(np.r_[-h, -h+radius*np.array([.15,.45,1.]),
                                   h-radius*np.array([1.,.45,.15]), h])
        points, normals, uv, faces = [], [], [], []
        for axis in range(3):
            u, v = (axis+1) % 3, (axis+2) % 3
            us, vs = samples(half[u]), samples(half[v])
            for sign in (-1, 1):
                start = len(points)
                for y in vs:
                    for x in us:
                        p = np.zeros(3); p[axis] = sign*half[axis]; p[u] = x; p[v] = y
                        core = np.clip(p, -inner, inner)
                        n = p-core; n /= np.linalg.norm(n)
                        points.append(np.asarray(center)+core+radius*n)
                        normals.append(n); uv.append((x/(2*half[u])+.5, y/(2*half[v])+.5))
                for j in range(len(vs)-1):
                    for i in range(len(us)-1):
                        k = start+j*len(us)+i
                        face = [k,k+1,k+1+len(us),k+len(us)]
                        faces.append(face if sign > 0 else face[::-1])
        return self.mesh(path, points, faces, material, uv, tile, normals)

    def lathe(self, path, profile, material, tile=None, scale=(1,1,1), center=(0,0,0), lobes=0.):
        count = 96
        points, uv, faces, normals = [], [], [], []
        lo, hi = min(z for r,z in profile), max(z for r,z in profile)
        for j,(r,z) in enumerate(profile):
            dr = profile[min(j+1,len(profile)-1)][0]-profile[max(j-1,0)][0]
            dz = profile[min(j+1,len(profile)-1)][1]-profile[max(j-1,0)][1]
            for i in range(count+1):
                a = -1.5*math.pi+i*2*math.pi/count
                radius = r*(1+lobes*math.cos(5*a))
                points.append(np.asarray(center)+np.asarray(scale)*[radius*math.cos(a),radius*math.sin(a),z])
                normal=np.array([dz*math.cos(a),dz*math.sin(a),-dr])/scale
                normal/=max(np.linalg.norm(normal),1e-12)
                normals.append(normal)
                uv.append((i/count, (z-lo)/max(hi-lo,1e-9)))
        for j in range(len(profile)-1):
            for i in range(count):
                k = j*(count+1)+i
                faces.append([k,k+1,k+count+2,k+count+1])
        return self.mesh(path, points, faces, material, uv, tile, normals)

    def tube(self, path, centers, radius, material, sides=10, tile=None):
        centers = np.asarray(centers)
        points, normals, uv, faces = [], [], [], []
        previous_axis = None
        for i,c in enumerate(centers):
            tangent = centers[min(i+1,len(centers)-1)]-centers[max(i-1,0)]
            if np.allclose(centers[0],centers[-1]) and i in (0,len(centers)-1):
                tangent=centers[1]-centers[-2]
            tangent /= np.linalg.norm(tangent)
            if previous_axis is None:
                axis=np.array([0.,0.,1.]) if abs(tangent[2])<.9 else np.array([0.,1.,0.])
                a=np.cross(tangent,axis)
            else:
                a=previous_axis-np.dot(previous_axis,tangent)*tangent
            a/=np.linalg.norm(a); b=np.cross(tangent,a); previous_axis=a
            for j in range(sides+1):
                angle = 2*math.pi*j/sides; n = a*math.cos(angle)+b*math.sin(angle)
                points.append(c+radius*n); normals.append(n); uv.append((j/sides,i/(len(centers)-1)))
        for i in range(len(centers)-1):
            for j in range(sides):
                k = i*(sides+1)+j
                faces.append([k,k+1,k+sides+2,k+sides+1])
        return self.mesh(path,points,faces,material,uv,tile,normals)


def rounded_rectangle(x, y, radius, z, samples=8):
    points = []
    for cx,cy,start in [(x-radius,y-radius,0),(-x+radius,y-radius,90),
                        (-x+radius,-y+radius,180),(x-radius,-y+radius,270)]:
        for angle in np.linspace(start,start+90,samples,endpoint=False):
            a = math.radians(angle)
            points.append((cx+radius*math.cos(a),cy+radius*math.sin(a),z))
    return points+[points[0]]
