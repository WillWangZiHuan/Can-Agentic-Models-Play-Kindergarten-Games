"""Render free surfaces and streams from the integrated water state."""
import math
import numpy as np
from pxr import Gf, UsdGeom, UsdShade, Vt

from .appearance import acrylic, pbr


class WaterDisplay:
    def __init__(self,stage,root,water):
        self.p=water.p
        self.meshes=[]
        self.menisci=[]
        self.jets=[]
        self.outlets=[]
        material=acrylic(stage,root+'/WaterMaterial')
        shader=UsdShade.Shader.Get(stage,material.GetPath().AppendChild('Surface'))
        shader.GetInput('glass_color').Set(Gf.Vec3f(.74,.94,.975))
        shader.GetInput('glass_ior').Set(1.333)
        shader.GetInput('depth').Set(.095)
        n=water.n+1
        rim=pbr(stage,root+'/WaterMeniscus',(.22,.66,.72),roughness=.15,metallic=.18)
        for i in range(2):
            mesh=UsdGeom.Mesh.Define(stage,root+f'/water_volume_{i}')
            # At each cross-section: front bottom, back bottom, back top, front top.
            faces=[[0,3,2,1],[4*n-4,4*n-3,4*n-2,4*n-1]]
            for j in range(n-1):
                for k in range(4):
                    a=4*j+k;b=4*j+(k+1)%4
                    faces.append([a,b,b+4,a+4])
            # Cross sections run along +X. The first cap points towards -X.
            mesh.CreateFaceVertexCountsAttr([4]*len(faces))
            mesh.CreateFaceVertexIndicesAttr([v for face in faces for v in face])
            mesh.CreateSubdivisionSchemeAttr('none')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            self.meshes.append(mesh.CreatePointsAttr())
            edge=UsdGeom.Mesh.Define(stage,root+f'/water_meniscus_{i}')
            edge.CreateSubdivisionSchemeAttr('none')
            edge.CreateDoubleSidedAttr(True)
            edge.CreateFaceVertexCountsAttr([4]*(n-1))
            edge.CreateFaceVertexIndicesAttr([v for j in range(n-1) for v in (2*j,2*j+2,2*j+3,2*j+1)])
            UsdShade.MaterialBindingAPI.Apply(edge.GetPrim()).Bind(rim)
            self.menisci.append(edge.CreatePointsAttr())
            for kind,ops_list in [('jet',self.jets),('outlet',self.outlets)]:
                jet=UsdGeom.Cylinder.Define(stage,root+f'/water_{kind}_{i}')
                jet.CreateHeightAttr(1.);jet.CreateRadiusAttr(1.)
                UsdShade.MaterialBindingAPI.Apply(jet.GetPrim()).Bind(material)
                ops=jet.GetOrderedXformOps()
                ops_list.append(ops if ops else (jet.AddTranslateOp(),jet.AddScaleOp()))
        self.update(water)

    def update(self,water):
        p=self.p
        for i,(cx,depth) in enumerate(zip(p['bin_x'],water.h)):
            heights=np.r_[depth[0],.5*(depth[1:]+depth[:-1]),depth[-1]]
            x=np.linspace(cx-p['tank_width_m']/2,cx+p['tank_width_m']/2,len(heights))
            front=p['bin_y']-p['tank_depth_m']/2
            back=p['bin_y']+p['tank_depth_m']/2
            floor=p['bin_floor']
            points=[point for xx,hh in zip(x,heights) for point in
                    [(xx,front,floor),(xx,back,floor),(xx,back,floor+hh),(xx,front,floor+hh)]]
            self.meshes[i].Set(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype=np.float32)))
            edge=[(xx,front-.00015,floor+hh+offset) for xx,hh in zip(x,heights) for offset in (-.0007,.0007)]
            self.menisci[i].Set(Vt.Vec3fArray.FromNumpy(np.asarray(edge,dtype=np.float32)))
            jx=(-.162,-.078)[i]
            bottom=floor+float(np.interp(jx,x,heights))-.0005
            top=.1815
            radius=max(.00001,math.sqrt(water.in_rate[i]/(math.pi*1.05)))
            move,scale=self.jets[i]
            move.Set(Gf.Vec3d(jx,p['bin_y'],(bottom+top)/2))
            scale.Set(Gf.Vec3d(radius,radius,top-bottom))
            out_top=floor-.004
            out_bottom=.009
            drain_x=cx-.35*p['tank_width_m']
            drain_y=front-.017
            move,scale=self.outlets[i]
            radius=max(.00001,math.sqrt(water.out_rate[i]/(math.pi*1.2)))
            move.Set(Gf.Vec3d(drain_x,drain_y,(out_bottom+out_top)/2))
            scale.Set(Gf.Vec3d(radius,radius,out_top-out_bottom))
