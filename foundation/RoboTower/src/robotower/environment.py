"""Native RoboDojo robot/table/cameras with procedural RoboTower objects."""
from copy import deepcopy
import json
import re
from pathlib import Path
import numpy as np
import torch
from pxr import Gf, UsdGeom, UsdPhysics
from isaacsim.core.prims import SingleRigidPrim
from env.environment.task_env import TaskEnv
from env.global_configs import ASSETS_PATH
from robotower.config import build_config
from robotower.commands import validate_control
from robotower.protocol import Episode, INSTRUCTION
from robotower import materials as m
from robotower.usd import body


class RoboTowerEnv(TaskEnv):
    def __init__(self, config, app, budget=100, layout_id=0):
        from robotower.motion_limits import POLICY
        config.robot.operating_limits = POLICY
        from robotower.calibration import validate_table, TABLE
        from robotower.scoring import PeakHeight
        from robotower.protocol import LAYOUT_IDS
        if layout_id not in LAYOUT_IDS: raise ValueError('Unknown layout')
        self.layout_id = layout_id
        self.peak = PeakHeight()
        config.robot.planner_tabletop_z = TABLE['top_z_m']
        self.motion_guard = None
        template=Path(ASSETS_PATH)/'Eval_Layout/RoboDojo/arx_x5/1/stack_blocks_0.json'
        native=json.loads(template.read_text())
        self.layout={k:deepcopy(native[k]) for k in ('Table','Room','Ground','Light') if k in native}
        validate_table(self.layout['Table'])
        self.episode=Episode(budget)
        self.objects={}
        self.initial={}
        self.kinds={}
        self.evaluation_steps=0
        self.final_evaluation=None
        self._robot_collision_geometry=None
        self.evaluation_observer=None
        self.physics_observer=None
        super().__init__(config,app)
        self.scene_manager.layout_manager.set_saved_layout(0,deepcopy(self.layout))

    @property
    def tabletop_z(self):
        t=self.layout['Table']
        return t['default_pos'][2]+t['scale'][2]/2

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        # Freeze square pixels explicitly. Otherwise the renderer may enforce
        # aspect ratio while the camera API still reports the configured fy.
        for camera in self.camera_manager.cameras[0]:
            camera.set_vertical_aperture(camera.get_horizontal_aperture() * 480 / 640, False)
        top=self.tabletop_z
        def add(name,boxes,xyz,color,mass=.05):
            pos=np.array([xyz[0],xyz[1],xyz[2]+top])
            path='/World/RoboTower/'+name
            body(self.stage,path,boxes,pos,color=color,mass=mass)
            self.objects[name]=SingleRigidPrim(path,name=name)
            self.initial[name]=(pos,np.array([1.,0,0,0]))
            return path
        from robotower.layouts import inventory
        for name,kind,(x,y) in inventory(self.layout_id):
            add(name,m.shape(kind),(x,y,.002),m.COLORS[kind],m.mass(kind))
            self.kinds[name]=kind

    def reset(self, seed=None, options=None):
        if self.sim is not None:
            raise RuntimeError('Create a new environment for a fresh episode')
        super().reset(seed=seed,options=options)
        # Native reload_scene temporarily parks the table offscreen. Restore it
        # before placing our procedural bodies. These are episode-start poses,
        # never an agent reset or an assembly shortcut.
        self.scene_manager.apply_saved_poses([0])
        for name,obj in self.objects.items():
            obj.initialize()
            pos,quat=self.initial[name]
            obj.set_world_pose(position=pos,orientation=quat)
            obj.set_linear_velocity(torch.zeros(3,device=self.device))
            obj.set_angular_velocity(torch.zeros(3,device=self.device))
        for _ in range(100):self.sim_step(render=False)
        from env.camera_manager.capture.render_sync import wait_for_latest_cameras
        wait_for_latest_cameras(self,min_passes=20)
        self.robot_manager.set_origin_endpose()
        self.robot_manager.set_robot_init_state()
        self.peak.observe(self.snapshot()["objects"], self.tabletop_z, 0)

    def control_template(self):
        return deepcopy(self.robot_manager.control_manager.prev_control[0])

    def act(self,control,physics_steps=10):
        from env.robot_manager.control_manager import MetaControl
        if self.episode.status!='running':raise RuntimeError('Episode ended')
        if type(physics_steps) is not int or not 1<=physics_steps<=250:
            raise ValueError('physics_steps must be 1..250')
        validate_control(control,self.control_template())
        control=deepcopy(control)
        for v in control.values():v.setdefault('velocity',[0.]*len(v['position']))
        if self.motion_guard:
            from robotower.motion_limits import JOINT_LIMITS, MAX_SPEED, MotionRejected
            for robot in self.robot_manager.robot_list:
                target = control[self.robot_manager.process_name(robot.arm_name)]
                q, v = np.asarray(target['position']), np.asarray(target['velocity'])
                if np.any(q < JOINT_LIMITS[:, 0]) or np.any(q > JOINT_LIMITS[:, 1]) or np.any(np.abs(v) > MAX_SPEED + .001):
                    self.hold_measured()
                    raise MotionRejected('joint_limit_rejected')
        for _ in range(physics_steps):
            if self.motion_guard:
                self.motion_guard.measured(self.motion_guard.feedback.read(), self.episode.physics_steps)
            self.step([MetaControl(control)])
            self.sim_step(render=False)
            self.episode.physics_steps+=1
            self.peak.observe(self.snapshot()["objects"], self.tabletop_z, self.episode.physics_steps)
            if self.physics_observer:self.physics_observer()
            if self.motion_guard:
                for robot in self.robot_manager.robot_list:
                    target = control[self.robot_manager.process_name(robot.arm_name)]['position']
                    if np.any(np.abs(self.robot_manager.get_joint(robot)[0] - target) > .35):
                        self.hold_measured()
                        raise MotionRejected('tracking_failed')
        if self.motion_guard:
            self.motion_guard.measured(self.motion_guard.feedback.read(), self.episode.physics_steps)
        self.robot_manager.control_manager.update_prev_control(0,MetaControl(control))

    def hold_measured(self):
        """Cancel all arm targets from encoders, without changing physical state."""
        from env.robot_manager.control_manager import MetaControl
        control = self.control_template()
        for robot in self.robot_manager.robot_list:
            control[self.robot_manager.process_name(robot.arm_name)] = {
                'position': self.robot_manager.get_joint(robot)[0].tolist(), 'velocity': [0.] * 6}
        self.step([MetaControl(control)])
        self.robot_manager.control_manager.update_prev_control(0, MetaControl(control))

    def snapshot(self):
        from robotower.scoring import vertices,rotation
        objects={}
        for name,obj in self.objects.items():
            pos,quat=obj.get_world_pose()
            spec={**m.describe(self.kinds[name]),'position':pos.tolist(),
                  'orientation_wxyz':quat.tolist(),'velocity':obj.get_linear_velocity().tolist()}
            spec['center_of_mass_world']=(rotation(spec['orientation_wxyz'])@np.array(spec['center_of_mass_local'])+np.array(spec['position'])).tolist()
            points=vertices(spec)
            spec['world_bounds']=[points.min(axis=0).tolist(),points.max(axis=0).tolist()]
            objects[name]=spec
        return {'objects':objects,'robot_joints':{r.arm_name:self.robot_manager.get_joint(r)[0].tolist()
                for r in self.robot_manager.robot_list},'status':self.episode.status,
                'robot_grippers':{r.arm_name:self.robot_manager.get_end_effector_real_val(r)[0].tolist()
                                  for r in self.robot_manager.robot_list},
                'interactions':self.episode.used,'physics_steps':self.episode.physics_steps,
                'evaluation_steps':self.evaluation_steps,
                'tabletop_z':self.tabletop_z}

    def robot_bounds(self):
        from robotower.scoring import SIGNS,rotation
        keys=self.robot_manager.robot_key
        if self._robot_collision_geometry is None:
            # USD geometry is static; collision meshes may be invisible. Cache
            # link-local bounds, then transform with LIVE physics link poses.
            cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,
                                      UsdGeom.Tokens.proxy,UsdGeom.Tokens.guide],False,True)
            self._robot_collision_geometry=[]
            for prim in self.stage.Traverse():
                match=re.search(r'/robot(\d+)(?:/|$)',str(prim.GetPath()).lower())
                if not match or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
                idx=int(match[1]);key=keys[idx];link=prim
                while link and not (link.HasAPI(UsdPhysics.RigidBodyAPI)
                                    and link.GetName() in key.body_names):link=link.GetParent()
                if not link:raise RuntimeError(f'Cannot map collision geometry to live robot link: {prim.GetPath()}')
                box=cache.ComputeRelativeBound(prim,link).ComputeAlignedRange()
                if box.IsEmpty():raise RuntimeError(f'Empty collision bounds: {prim.GetPath()}')
                lo,hi=np.array(box.GetMin()),np.array(box.GetMax())
                corners=(lo+hi)/2+SIGNS*(hi-lo)/2
                self._robot_collision_geometry.append((idx,key.body_names.index(link.GetName()),corners))
            if not self._robot_collision_geometry:raise RuntimeError('No robot collision bounds')
        poses=[key.data.body_link_pose_w[0].detach().cpu().numpy() for key in keys]
        result=[]
        for idx,link,corners in self._robot_collision_geometry:
            pose=poses[idx][link]
            points=corners@rotation(pose[3:]).T+pose[:3]
            result.append([points.min(0).tolist(),points.max(0).tolist()])
        return result

    def evaluate(self):
        from robotower.scoring import score
        # No control changes or object edits. The agent must clear the robots.
        # Fixed 3 s observation belongs to the evaluator, not the agent budget.
        frames=[];bounds=[]
        for i in range(round(3/self.dt)+1):
            state=self.snapshot()
            frames.append(state['objects'])
            bounds.append(self.robot_bounds())
            if self.evaluation_observer:self.evaluation_observer(state,bounds[-1])
            if i < round(3/self.dt):
                self.sim_step(render=False)
                self.evaluation_steps+=1
                if self.physics_observer:self.physics_observer()
        result=score(frames,bounds,self.tabletop_z,self.dt)
        result.update(peak_height_m=self.peak.height_m, peak_physics_step=self.peak.physics_step,
                      submission_height_m=result['height_m'])
        result['robot_pose_source']='live articulation body_link_pose_w'
        result['robot_collision_geometry_count']=len(self._robot_collision_geometry)
        if self.episode.status in ('submitted','budget_exhausted'):self.final_evaluation=result
        return result

    def run_reward(self):
        return [self.final_evaluation['height_m'] if self.final_evaluation else 0.]

    def gen_instruction(self,env_idx=0):return [INSTRUCTION]
