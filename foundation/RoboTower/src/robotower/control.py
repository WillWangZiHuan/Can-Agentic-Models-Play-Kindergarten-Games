"""Bounded Cartesian control adapted from RoboDojo seven_blocks (MIT)."""

import json
import math

import numpy as np
from transforms3d.quaternions import mat2quat, quat2mat
from robotower.robot_feedback import RobotFeedback
from robotower.motion_limits import MotionGuard, MotionRejected, MAX_SPEED


class SpatialControl:
    def __init__(self, env, record):
        self.env, self.record = env, record
        self.manager = env.robot_manager
        self.robots = {robot.arm_name: robot for robot in self.manager.robot_list}
        self.feedback = RobotFeedback(self.manager)
        self.guard = MotionGuard(self.feedback)
        env.motion_guard = self.guard

    def state(self):
        state = self.feedback.read()
        episode = self.env.episode
        state["status"] = episode.status
        state["physics_steps"] = episode.physics_steps
        state["interactions"] = episode.used
        state["remaining_budget"] = None if episode.budget is None else max(0, episode.budget - episode.used)
        return state

    def evaluator_state(self):
        state = self.env.snapshot()
        state["robot_tcp"] = {}
        for name, robot in self.robots.items():
            pose = self.manager.get_real_endpose(robot)[0]
            tcp = pose[:3] + float(robot.gripper_bias) * quat2mat(pose[3:])[:, 0]
            state["robot_tcp"][name] = {
                "position": tcp.tolist(), "orientation_wxyz": pose[3:].tolist(),
                "base_position": list(robot.default_root_pos),
                "gripper_joints": self.manager.get_end_effector_real_val(robot)[0].tolist(),
            }
        table = self.env.layout["Table"]
        state["tabletop_z"] = table["default_pos"][2] + table["scale"][2] / 2
        return state

    def control(self):
        return json.loads(json.dumps(self.env.control_template(), default=lambda v: v.tolist()))

    def execute(self, request):
        self.guard.begin()
        start_tick = self.env.episode.physics_steps
        try:
            return self._execute(request)
        except MotionRejected as exc:
            self.record({"event": "motion_rejected", "reason": exc.reason, "request": request})
            if hasattr(self.env, "hold_measured"):
                self.env.hold_measured()
            return {"executed": self.env.episode.physics_steps > start_tick, "planning_status": exc.reason}

    def hold_control(self):
        state = self.feedback.read()
        control = self.control()
        for name in self.robots:
            control[self.manager.process_name(name)] = {"position": state["robot_joints"][name], "velocity": [0.] * 6}
        return control

    def _execute(self, request):
        op = request["op"]
        if op == "wait":
            steps = request.get("physics_steps", 250)
            self.env.act(self.hold_control(), steps)
            return {"executed": True}
        if op == "act":
            from robotower.commands import validate_control
            control = request["control"]
            validate_control(control, self.control())
            steps = request.get("physics_steps", 10)
            if type(steps) is not int or not 1 <= steps <= 250:
                raise ValueError("physics_steps must be 1..250")
            for robot in self.robots.values():
                target = control[self.manager.process_name(robot.gripper_name)]
                value = target['position'][0]
                low, high = sorted(robot.gripper_scale)
                mimic = robot.gripper_move['mimic']
                if not low <= value <= high or not np.isclose(
                        target['position'][1], value * mimic[1] + mimic[2], atol=1e-6, rtol=0):
                    raise MotionRejected('joint_limit_rejected')
                if np.any(np.asarray(target.get('velocity', [0., 0.])) != 0):
                    raise MotionRejected('velocity_command_rejected')
            state = self.feedback.read()
            trajectories = {}
            for arm in self.robots:
                target = control[self.manager.process_name(arm)]
                if np.any(np.asarray(target.get("velocity", [0.] * 6)) != 0):
                    raise MotionRejected("velocity_command_rejected")
                start = np.asarray(state["robot_joints"][arm])
                q = np.linspace(start, target["position"], steps + 1)[1:]
                v = np.diff(np.vstack([start, q]), axis=0) / .004
                self.guard.trajectory(arm, start, q, v, state["robot_grippers"][arm])
                trajectories[arm] = (q, v)
            command = self.hold_control()
            for key, target in control.items():
                if "_ee_" in key:
                    command[key] = {"position": target["position"], "velocity": [0., 0.]}
            for i in range(steps):
                for arm, (q, v) in trajectories.items():
                    command[self.manager.process_name(arm)] = {"position": q[i].tolist(), "velocity": v[i].tolist()}
                self.env.act(command, 1)
            self.env.hold_measured()
            return {"executed": True}
        robot = self.robots[request["arm"]]
        if op == "gripper":
            opening = request["opening"]
            if type(opening) not in (float, int) or not math.isfinite(opening) or not 0 <= opening <= 1:
                raise ValueError("opening must be a finite number in [0,1]")
            low, high = robot.gripper_scale
            value = low + opening * (high - low)
            mimic = robot.gripper_move["mimic"]
            control = self.hold_control()
            control[self.manager.process_name(robot.gripper_name)] = {
                "position": [value, value * mimic[1] + mimic[2]]}
            self.env.act(control, 250)
            return {"executed": True}
        if op != "move":
            raise ValueError(f"Unknown spatial operation: {op}")
        tcp = np.asarray(request["tcp"], dtype=float)
        if tcp.shape != (3,) or not np.isfinite(tcp).all():
            raise ValueError("tcp requires three finite coordinates in metres")
        self.guard.target(tcp)
        if "orientation_wxyz" in request:
            quat = np.asarray(request["orientation_wxyz"], dtype=float)
            if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-6:
                raise ValueError("orientation_wxyz requires a nonzero finite quaternion")
            quat /= math.hypot(*quat)
            rotation = quat2mat(quat)
        else:
            tilt, yaw = np.deg2rad([request.get("tilt_degrees", 0), request.get("yaw_degrees", 0)])
            if not np.isfinite([tilt, yaw]).all():
                raise ValueError("tilt and yaw must be finite")
            rotation = np.array([[0., -1., 0.],
                                 [np.sin(tilt), 0., np.cos(tilt)],
                                 [-np.cos(tilt), 0., np.sin(tilt)]])
            rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                                 [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]]) @ rotation
            quat = mat2quat(rotation)
        wrist = tcp - float(robot.gripper_bias) * rotation[:, 0]
        planner = self.manager.planner[robot.robot_name]
        joints = self.manager.get_joint(robot)[0]
        target = [*wrist, *quat]
        plan = planner.plan_path(joints, target, list(robot.entity_origin_pose))
        self.record({"event": "agent_motion_plan", "request": request, "status": plan["status"],
                     "reason": plan.get("reason"), "selected_joint_goal": plan.get("selected_joint_goal"),
                     "start_joints": np.asarray(joints).tolist(),
                     "position": np.asarray(plan.get("position", [])).tolist(),
                     "velocity": np.asarray(plan.get("velocity", [])).tolist()})
        if plan["status"] != "Success":
            return {"executed": False, "planning_status": "failed"}
        if len(plan["position"]) + 125 > 1000:
            return {"executed": False, "planning_status": "duration_exceeded"}
        statistics = self.guard.trajectory(robot.arm_name, joints, plan["position"], plan["velocity"],
                                          self.feedback.read()["robot_grippers"][robot.arm_name])
        self.record({"event": "motion_accepted", **statistics})
        control = self.hold_control()
        key = self.manager.process_name(robot.arm_name)
        for positions, velocities in zip(plan["position"], plan["velocity"], strict=True):
            control[key] = {"position": positions.tolist(), "velocity": velocities.tolist()}
            self.env.act(control, 1)
        control[key]["velocity"] = [0.] * len(control[key]["position"])
        self.env.act(control, 125)
        measured = self.feedback.read()["robot_tcp"][robot.arm_name]
        actual_wrist = np.asarray(measured["position"]) - float(robot.gripper_bias) * quat2mat(measured["orientation_wxyz"])[:, 0]
        error = float(np.linalg.norm(actual_wrist - wrist))
        if error > .02:
            self.env.hold_measured()
        return {"executed": True, "planning_status": "success" if error <= .02 else "tracking_failed",
                "wrist_tracking_error_m": error}
