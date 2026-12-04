"""Robot proprioception from encoders and a fixed robot calibration only."""
import hashlib
from pathlib import Path

import numpy as np
from transforms3d.quaternions import mat2quat, quat2mat

from robotower.robot_kinematics import RobotGeometry
from robotower.observation_base import ARMS, CALIBRATION, require


class RobotFeedback:
    def __init__(self, manager):
        self.manager = manager
        self.models, self.bases, self.biases, self.provenance = {}, {}, {}, {}
        for robot in manager.robot_list:
            name = robot.arm_name
            require(name in ARMS)
            require(float(robot.gripper_bias) == CALIBRATION["tcp_offset_local_x_m"])
            expected_x = -.3 if name == "left_arm" else .3
            require(list(robot.default_root_pos) == [expected_x, -.45, .765])
            require(list(robot.default_root_rot) == [.707, 0, 0, .707])
            path = Path(robot.urdf_path)
            self.models[name] = RobotGeometry(path)
            base = np.eye(4)
            base[:3, :3] = quat2mat(robot.default_root_rot)
            base[:3, 3] = robot.default_root_pos
            self.bases[name] = base
            self.biases[name] = float(robot.gripper_bias)
            self.provenance[name] = {
                "urdf_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "base_pose": [*robot.default_root_pos, *robot.default_root_rot],
                "tcp_bias_m": self.biases[name], "ee_link": robot.ee_link_name,
                "arm_joint_names": list(robot.arm_joints_name),
                "gripper_joint_names": list(robot.gripper_joints_name),
            }

    def public_model(self):
        from robotower.calibration import validate_robot_model
        result = {}
        for arm, model in self.models.items():
            result[arm] = {**self.provenance[arm], "root_link": model.root,
                "joints": [{"name": n, "type": kind, "parent": parent, "child": child,
                            "parent_from_joint": origin.tolist(), "axis": axis.tolist()}
                           for n, kind, parent, child, origin, axis in model.joints]}
        validate_robot_model(result)
        return result

    def read(self):
        state = {"robot_joints": {}, "robot_grippers": {}, "robot_tcp": {}}
        for robot in self.manager.robot_list:
            name = robot.arm_name
            joints = self.manager.get_joint(robot)[0].tolist()
            gripper = self.manager.get_end_effector_real_val(robot)[0].tolist()
            positions = dict(zip(robot.arm_joints_name, joints, strict=True))
            positions.update(zip(robot.gripper_joints_name, gripper, strict=True))
            wrist = self.bases[name] @ self.models[name].poses(positions)[robot.ee_link_name]
            tcp = wrist[:3, 3] + self.biases[name] * wrist[:3, 0]
            state["robot_joints"][name] = joints
            state["robot_grippers"][name] = gripper
            state["robot_tcp"][name] = {
                "position": tcp.tolist(), "orientation_wxyz": mat2quat(wrist[:3, :3]).tolist(),
                "base_position": self.bases[name][:3, 3].tolist(), "gripper_joints": gripper,
            }
        return state
