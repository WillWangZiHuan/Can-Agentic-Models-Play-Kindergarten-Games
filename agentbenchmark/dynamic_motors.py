"""Drive external fixtures through PhysX kinematic targets, not pose teleports.

API reference (107.3, matching Isaac 5.1 generation):
https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html#omni.physics.tensors.impl.api.RigidBodyView.set_kinematic_targets
"""
import numpy as np
from .dynamic_motion import motor_poses,target_position


class MotorDriver:
    def __init__(self,scene,stage,root='/World',tabletop_z=0.,device=None):
        import omni.physics.tensors as tensors
        self.scene,self.stage,self.root,self.tabletop_z=scene,stage,root,tabletop_z
        self.device=device
        self.sim=tensors.create_simulation_view('torch' if device else 'numpy')
        self.sim.set_subspace_roots('/')
        self.views={name:self.sim.create_rigid_body_view(root+'/'+name)
                    for name in scene.parameters['kinematic']}
        if any(view.count!=1 for view in self.views.values()):
            raise RuntimeError('Every fixture needs exactly one kinematic rigid-body view')
        if device:
            import torch
            self.indices=torch.tensor([0],dtype=torch.int32,device=device)
        else:self.indices=np.array([0],dtype=np.uint32)
        self.marker=None
        if scene.task=='push':
            from pxr import UsdGeom
            self.marker=next(op for op in UsdGeom.Xformable(stage.GetPrimAtPath(root+'/moving_target')).GetOrderedXformOps()
                             if op.GetOpType()==UsdGeom.XformOp.TypeTranslate)

    def apply(self,t):
        for name,pose in motor_poses(self.scene,t).items():
            x,y,z,w,qx,qy,qz=pose
            target=[[x,y,z+self.tabletop_z,qx,qy,qz,w]]
            if self.device:
                import torch
                data=torch.tensor(target,dtype=torch.float32,device=self.device)
            else:data=np.array(target,dtype=np.float32)
            self.views[name].set_kinematic_targets(data,self.indices)
        if self.marker:
            from pxr import Gf
            x,y=target_position(self.scene,t)
            self.marker.Set(Gf.Vec3d(x,y,0.))
