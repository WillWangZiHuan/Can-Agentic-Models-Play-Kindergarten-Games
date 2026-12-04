"""External apparatus dynamics. Robot control and sensor access use the common native path."""
import gzip
import json

import torch
from pxr import Gf, UsdGeom

from .challenge_evaluation import angle, audit, target
from .challenge_optics import optical_path
from .native import AgentBenchmarkEnv


class ChallengeEnv(AgentBenchmarkEnv):
    def __init__(self,config,app,scene,*args,**kwargs):
        self.clock=None
        if scene.task=="pendulums":config.sim.use_fabric=True
        super().__init__(config,app,scene,*args,**kwargs)

    def reset(self,*args,**kwargs):
        self.clock=None
        super().reset(*args,**kwargs)
        self.clock=0
        if self.task_scene.task=='pendulums':
            from .dynamic_motors import MotorDriver
            self.reference=MotorDriver(self.task_scene,self.stage,'/World/Tabletop',self.tabletop_z,self.device)
        if self.task_scene.task=='bins':
            from .water_tanks import WaterTanks
            from .water_display import WaterDisplay
            self.water=WaterTanks(self.task_scene.parameters)
            self.water_tick=0
            self.water_display=WaterDisplay(self.stage,'/World/Tabletop',self.water)
        if self.task_scene.task in ('bins','mirror'):
            import carb.settings
            settings=carb.settings.get_settings()
            settings.set_string('/rtx/rendermode','PathTracing')
            settings.set_int('/rtx/pathtracing/spp',8)
            settings.set_int('/rtx/pathtracing/totalSpp',96)
            settings.set_bool('/rtx/pathtracing/fractionalCutoutOpacity',True)
            settings.set_bool('/rtx/raytracing/fractionalCutoutOpacity',True)
            if self.task_scene.task=='bins':
                settings.set_int('/rtx/pathtracing/maxBounces',12)
                settings.set_float('/rtx/translucency/worldEps',.0002)
        if self.task_scene.task=='mirror':
            from .beam_display import BeamDisplay
            root='/World/Tabletop'
            self.beam=BeamDisplay(self.stage,root)
            self.target_position=UsdGeom.Xformable(self.stage.GetPrimAtPath(root+'/target')).GetOrderedXformOps()[0]

    def sim_step(self,render=True):
        if self.clock is not None:
            if self.task_scene.task=='pendulums' and self.clock==0:
                v=self.task_scene.parameters['follower_initial_speed']
                obj=self.objects['pendulum_1']
                obj.set_angular_velocity(torch.tensor([0.,v,0.],device=self.device))
                com,_=obj.get_com()
                obj.set_linear_velocity(torch.tensor([float(com.flatten()[2])*v,0.,0.],device=self.device))
            if self.task_scene.task=='pendulums':
                self.reference.apply((self.clock+1)*self.dt)
            self.clock+=1
        return super().sim_step(render=render)

    def capture_frame(self,tick):
        frame=super().capture_frame(tick)
        if self.clock is not None and self.task_scene.task=='mirror' and hasattr(self,'beam'):
            p=self.task_scene.parameters
            self.target_position.Set(Gf.Vec3d(*target(p,frame.t))-Gf.Vec3d(0,.001,0))
            self.beam.update(p['source'],*optical_path(p,frame))
        if self.clock is not None and self.task_scene.task=='bins' and tick>self.water_tick:
            if tick!=self.water_tick+1:
                raise RuntimeError('Missing physics tick for water integration')
            self.water.step((tick-1)*self.dt,self.dt,angle(frame.poses['splitter']))
            self.water_tick=tick
            self.water_display.update(self.water)
        return frame

    def audit_contacts(self,trace):
        self.contacts.close()
        with gzip.open(self.output/'contacts.jsonl.gz','rt') as stream:
            return audit(self.task_scene,trace,(json.loads(line) for line in stream))
