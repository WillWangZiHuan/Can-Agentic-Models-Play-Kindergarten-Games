"""Isaac 5.1 backend. Import only after AppLauncher has started Kit.

Control and live robot bounds reuse the pinned RoboTower implementation. Task
creation, state recording and scoring belong to AgentBenchmark, not the tower runner.
"""
from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import re

import numpy as np
import torch
from pxr import Gf, UsdGeom, UsdPhysics
from isaacsim.core.prims import SingleRigidPrim, SingleXFormPrim
from env.environment.task_env import TaskEnv
from env.global_configs import ASSETS_PATH
from robotower.calibration import TABLE, validate_table
from robotower.commands import validate_control
from robotower.control import SpatialControl
from robotower.environment import RoboTowerEnv
from robotower.motion_limits import POLICY, JOINT_LIMITS, MAX_SPEED, MotionRejected
from robotower.rgb import RGBCapture

from .contacts import NativeContacts, audit_contacts
from .native_scene import mount_scene
from .observation import packet
from .protocol import Episode, public_task
from .trajectory import tabletop_frame


class AgentBenchmarkEnv(TaskEnv):
    # These foundation methods depend on robot geometry/encoders, never task materials.
    control_template = RoboTowerEnv.control_template
    hold_measured = RoboTowerEnv.hold_measured
    robot_bounds = RoboTowerEnv.robot_bounds

    def __init__(self, config, app, scene, asset, output, budget, record):
        if config.sim.dt != .004:
            raise ValueError("Robot control is calibrated for 4 ms; use passive tests for 2 ms")
        self.task_scene, self.asset, self.output, self.record = scene, Path(asset), Path(output), record
        config.robot.operating_limits = POLICY
        config.robot.planner_tabletop_z = TABLE["top_z_m"]
        # Build the project-specific fixed-mount planner after robot geometry is
        # available, without changing the pinned foundation factory or files.
        for robot_config in config.robot.robots:
            robot_config.need_planner = False
        template = Path(ASSETS_PATH) / "Eval_Layout/RoboDojo/arx_x5/1/stack_blocks_0.json"
        layout = json.loads(template.read_text())
        self.layout = {k: deepcopy(layout[k]) for k in ("Table", "Room", "Ground", "Light") if k in layout}
        validate_table(self.layout["Table"])
        self.episode = Episode(budget)
        self.motion_guard = None
        self.physics_observer = None
        self._robot_collision_geometry = None
        self.evaluation_steps = 0
        self.objects, self.fixed = {}, {}
        self.contacts = self.video = None
        self.trigger = None
        self.trigger_used = False
        super().__init__(config, app)
        from .planner import MountedX5Planner
        for robot in self.robot_manager.robot_list:
            if robot.robot_type != "arm":
                raise ValueError("AgentBenchmark expects the calibrated X5 arms")
            planner = MountedX5Planner(
                robot_origin_pose=[0., 0., 0., 1., 0., 0., 0.],
                active_joints_name=robot.arm_joints_name, all_joints=robot.arm_joints_name,
                dt=self.dt, yml_path=robot.curobo_yml_path,
                table_height=self.tabletop_z - robot.entity_origin_pose[2], operating_limits=POLICY)
            self.robot_manager.planner[robot.robot_name] = planner
            self.robot_manager.ik_solver[robot.robot_name] = planner
        self.scene_manager.layout_manager.set_saved_layout(0, deepcopy(self.layout))

    @property
    def tabletop_z(self):
        return TABLE["top_z_m"]

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        for camera in self.camera_manager.cameras[0]:
            camera.set_vertical_aperture(camera.get_horizontal_aperture() * 480 / 640, False)
        paths = mount_scene(self.stage, self.asset, self.task_scene, self.tabletop_z)
        actor_names = {}
        for body in self.task_scene.bodies:
            if body.name == "table":
                continue
            path = paths[body.name]
            if body.static:
                self.fixed[body.name] = SingleXFormPrim(path, name=body.name, reset_xform_properties=False)
            else:
                self.objects[body.name] = SingleRigidPrim(path, name=body.name)
                actor_names[path] = body.name
        if self.task_scene.task == "domino":
            self._create_trigger()
            actor_names["/World/TabletopTrigger"] = "trigger"
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if re.search(r"/robot\d+/", path.lower()) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                actor_names[path] = "robot:" + path
        if not any(x.startswith("robot:") for x in actor_names.values()):
            raise RuntimeError("No actual robot rigid links found for contact reporting")
        self.contacts = NativeContacts(self.stage, actor_names, self.output / "contacts.jsonl.gz")
        (self.output / "contact_actors.json").write_text(json.dumps(actor_names, indent=2) + "\n")

    def _create_trigger(self):
        """A small kinematic actuator follows one fixed stroke after submission."""
        from .geometry import rotation
        first = self.task_scene.parameters["order"][0]
        pose = self.task_scene.parameters["intact_poses"][first]
        self.trigger_direction = rotation(pose[3:])[:, 0]
        self.trigger_start = np.asarray(pose[:3]) - .030 * self.trigger_direction
        self.trigger_start[2] = self.tabletop_z + .045
        path = "/World/TabletopTrigger"
        shape = UsdGeom.Sphere.Define(self.stage, path)
        shape.CreateRadiusAttr(.004)
        shape.AddTranslateOp().Set(Gf.Vec3d(*self.trigger_start))
        shape.CreateDisplayColorAttr([Gf.Vec3f(.25, .25, .25)])
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        rigid = UsdPhysics.RigidBodyAPI.Apply(shape.GetPrim())
        rigid.CreateKinematicEnabledAttr(True)
        self.trigger = SingleRigidPrim(path, name="agentbenchmark_trigger")

    def initialize_task_materials(self):
        pass

    def reset(self, seed=None, options=None):
        if self.sim is not None:
            raise RuntimeError("New episode requires a new native process")
        super().reset(seed=seed, options=options)
        self.scene_manager.apply_saved_poses([0])
        from .appearance import bind_table
        bind_table(self.stage, self.stage.GetPrimAtPath(self.scene_manager._tables[0].prim_path))
        from pxr import UsdLux
        from env.global_configs import ASSETS_PATH
        from .studio import light_rig
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI):
                UsdLux.LightAPI(prim).GetIntensityAttr().Set(0.)
        light_rig(self.stage,Path(ASSETS_PATH)/'Background/brown_photostudio_02_4k.hdr',
                  offset=(0,0,self.tabletop_z))
        # Explicit episode initialization, before any policy observation or recording.
        for body in self.task_scene.bodies:
            if body.static:
                continue
            obj = self.objects[body.name]
            obj.initialize()
            obj.set_world_pose(np.asarray(body.position) + [0, 0, self.tabletop_z], np.asarray(body.q))
            if body.name not in self.task_scene.parameters.get('kinematic',[]):
                obj.set_linear_velocity(torch.zeros(3, device=self.device))
                obj.set_angular_velocity(torch.zeros(3, device=self.device))
        if self.trigger is not None:
            self.trigger.initialize()
            self.trigger.set_world_pose(self.trigger_start)
        self.initialize_task_materials()
        from .initialization import settling_seconds, screen
        settling = [self.capture_frame(0)]
        with (self.output / "initialization_frames.jsonl").open("x") as stream:
            stream.write(json.dumps(asdict(settling[0]), allow_nan=False) + "\n")
            stream.flush()
            for tick in range(1, round(settling_seconds(self.task_scene) / self.dt) + 1):
                self.sim_step(render=False)
                settling.append(self.capture_frame(tick))
                stream.write(json.dumps(asdict(settling[-1]), allow_nan=False) + "\n")
                stream.flush()
        self.initialization_screen = screen(self.task_scene, settling, self.dt)
        from env.camera_manager.capture.render_sync import wait_for_latest_cameras
        wait_for_latest_cameras(self, min_passes=20)
        self.robot_manager.set_origin_endpose()
        self.robot_manager.set_robot_init_state()
        self.spatial = SpatialControl(self, self.record)
        self.rgb = RGBCapture(self.camera_manager, self.spatial.feedback, self.output)
        self._audit_setup()
        if self.task_scene.task == "rods":
            # Apply after renderer initialization, which resets its presets.
            # The 1 m screen-space approximation cuts off these thin rods.
            import carb
            carb.settings.get_settings().set_float("/rtx/translucency/worldEps", .0005)
            wait_for_latest_cameras(self, min_passes=20)

    def _audit_setup(self):
        checks = {}
        inertia_differences = {}
        for body in self.task_scene.bodies:
            if body.static:
                continue
            obj = self.objects[body.name]
            mass, com, inertia = body.mass_properties()
            native_com, _ = obj.get_com()
            native_inertia = np.asarray(obj._rigid_prim_view.get_inertias()[0].tolist()).reshape(3, 3, order="F")
            checks[body.name] = {
                "mass": bool(np.isclose(float(obj.get_mass()), mass, rtol=1e-5)),
                "com": bool(np.allclose(np.asarray(native_com.tolist()).reshape(3), com, atol=1e-7)),
                "inertia": bool(np.allclose(native_inertia, inertia, rtol=1e-5, atol=1e-10))}
            if not checks[body.name]['inertia']:
                inertia_differences[body.name]={'expected':inertia.tolist(),'readback':native_inertia.tolist()}
        planners = {}
        for name, robot in self.spatial.robots.items():
            planner = self.spatial.manager.planner[robot.robot_name]
            if set(planner.scene_model) != {"cuboid"} or set(planner.scene_model["cuboid"]) != {"table"}:
                raise RuntimeError("Undeclared planner map; do not expose task truth")
            table = planner.scene_model["cuboid"]["table"]
            top = table["pose"][2] + table["dims"][2] / 2 + robot.entity_origin_pose[2]
            if not np.isclose(top, self.tabletop_z, atol=1e-9, rtol=0):
                raise RuntimeError("Planner/table calibration mismatch")
            planners[name] = {"fixed_scene": planner.scene_model, "operating_limits": planner.operating_limits,
                              "allowed_static_pair": ["base_link", "table"],
                              "base_self_collision_preserved": True,
                              "task_truth_map_provided": False}
        report = {"materials": checks, "inertia_differences":inertia_differences, "planners": planners, "initial": asdict(self.capture_frame(0)),
                  "screen": self.initialization_screen,
                  "native_physics_started": True,
                  "native_task_accepted": False}
        (self.output / "initialization.json").write_text(json.dumps(report, indent=2) + "\n")
        if not all(all(check.values()) for check in checks.values()):
            raise RuntimeError("Native mass/inertia mismatch; inspect initialization.json")
        if not self.initialization_screen["passed"]:
            raise RuntimeError("Initial scene is unstable or damaged; inspect initialization.json")
        with gzip.open(self.output / "setup_contact_events.json.gz", "xt", encoding="utf-8", compresslevel=1) as stream:
            # Encode each complete event with the C JSON encoder while bounding
            # temporary memory to one event. The decoded record stays identical.
            stream.write('{"phase": "initialization_before_tick_zero", "events": [')
            for index, event in enumerate(self.contacts.events):
                if index:
                    stream.write(', ')
                stream.write(json.dumps(event, allow_nan=False))
            stream.write(']}\n')
        self.contacts.events.clear()

    def _after_step(self):
        if self.physics_observer:
            self.physics_observer()
        if self.video:
            self.video.step()

    def act(self, control, physics_steps=10):
        from env.robot_manager.control_manager import MetaControl
        if self.episode.status != "running":
            raise RuntimeError("Episode ended")
        if type(physics_steps) is not int or not 1 <= physics_steps <= 250:
            raise ValueError("physics_steps must be 1..250")
        validate_control(control, self.control_template())
        control = deepcopy(control)
        for target in control.values():
            target.setdefault("velocity", [0.] * len(target["position"]))
        for robot in self.robot_manager.robot_list:
            target = control[self.robot_manager.process_name(robot.arm_name)]
            q, velocity = np.asarray(target["position"]), np.asarray(target["velocity"])
            if np.any(q < JOINT_LIMITS[:, 0]) or np.any(q > JOINT_LIMITS[:, 1]) or np.any(np.abs(velocity) > MAX_SPEED + .001):
                self.hold_measured()
                raise MotionRejected("joint_limit_rejected")
        for _ in range(physics_steps):
            if self.episode.physics_steps == getattr(self, "decision_deadline", None):
                from .api_clock import DecisionDeadline
                raise DecisionDeadline
            self.motion_guard.measured(self.motion_guard.feedback.read(), self.episode.physics_steps)
            self.step([MetaControl(control)])
            self.sim_step(render=False)
            self.episode.physics_steps += 1
            self._after_step()
            for robot in self.robot_manager.robot_list:
                target = control[self.robot_manager.process_name(robot.arm_name)]["position"]
                if np.any(np.abs(self.robot_manager.get_joint(robot)[0] - target) > .35):
                    self.hold_measured()
                    raise MotionRejected("tracking_failed")
        self.motion_guard.measured(self.motion_guard.feedback.read(), self.episode.physics_steps)
        self.robot_manager.control_manager.update_prev_control(0, MetaControl(control))

    def execute(self, request):
        return self.spatial.execute(request)

    def capture_frame(self, tick):
        poses = {}
        for body in self.task_scene.bodies:
            if body.name == "table":
                obj = self.scene_manager._tables[0]
            else:
                obj = self.fixed[body.name] if body.static else self.objects[body.name]
            position, orientation = obj.get_world_pose()
            poses[body.name] = [*np.asarray(position).tolist(), *np.asarray(orientation).tolist()]
        return tabletop_frame(tick, self.dt, poses, self.robot_bounds(), self.tabletop_z)

    def record_contacts(self, tick):
        self.contacts.record(tick)

    def observe(self, event, feedback=None):
        from env.camera_manager.capture.render_sync import wait_for_latest_cameras
        from .sensor_audit import write_sensor_audit
        from robotower.observation_audit import write_native_audit
        wait_for_latest_cameras(self, min_passes=2)
        state = self.spatial.state()
        tag = f"call_{self.episode.used:05d}"
        images, sensors = self.rgb.capture(tag, self.capture_manager.step(), state)
        write_sensor_audit(self.rgb, sensors, self.output / "sensor_audit.jsonl", tag,
                           fabric=bool(self.sim_cfg.sim.use_fabric))
        write_native_audit(self.spatial, self.output / "robot_audit.jsonl", tag)
        return packet(self.task_scene.task, self.episode.budget, event, state, self.spatial.control(), images,
                      sensors, feedback, self.spatial.feedback.public_model() if event == "ready" else None)

    def advance_evaluation(self, steps):
        if self.episode.status not in ("submitted", "budget_exhausted"):
            raise RuntimeError("Cannot evaluate an active or interrupted episode")
        if self.video:
            self.video.phase = "evaluation"
        for _ in range(steps):
            self.sim_step(render=False)
            self.evaluation_steps += 1
            self._after_step()

    def trigger_domino(self):
        if self.trigger is None or self.trigger_used or self.episode.status not in ("submitted", "budget_exhausted"):
            raise RuntimeError("Invalid trigger request")
        self.trigger_used = True
        duration_steps = round(.2 / self.dt)
        positions = []
        for distance in [*np.linspace(0, .030, duration_steps + 1)[1:],
                         *np.linspace(.030, 0, duration_steps + 1)[1:]]:
            position = self.trigger_start + distance * self.trigger_direction
            positions.append(position.tolist())
            self.trigger.set_world_pose(position)
            self.advance_evaluation(1)
        (self.output / "trigger.json").write_text(json.dumps({"kind": "kinematic_sphere_stroke",
            "positions_world": positions, "dt": self.dt, "radius_m": .004,
            "target": self.task_scene.parameters["order"][0], "materials_teleported": False,
            "contact_acceptance": "pending; see contact_audit"}, indent=2) + "\n")

    def audit_contacts(self, trace):
        # All terminal physics is recorded. Close the stream to write its CRC and
        # length footer before the evaluator reads the complete compressed file.
        self.contacts.close()
        with gzip.open(self.output / "contacts.jsonl.gz", "rt", encoding="utf-8") as source:
            return audit_contacts(self.task_scene, (json.loads(line) for line in source), len(trace.frames),
                                  round(trace.decision_end / self.dt),
                                  None if trace.trigger_time is None else round(trace.trigger_time / self.dt), dt=self.dt)

    def snapshot(self):
        return asdict(self.capture_frame(self.episode.physics_steps + self.evaluation_steps))

    def run_reward(self):
        return [0.]  # Scores are only written by the isolated terminal evaluator.

    def gen_instruction(self, env_idx=0):
        return [public_task(self.task_scene.task, self.episode.budget)["rules"]]

    def close(self):
        if self.contacts:
            self.contacts.close()
        super().close()


# Historical controllers import this class by its original name.
