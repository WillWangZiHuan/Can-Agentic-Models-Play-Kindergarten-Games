"""Three RGB cameras with fixed calibration and encoder-derived extrinsics."""
from pathlib import Path
import json
import numpy as np
from transforms3d.euler import euler2mat
from transforms3d.quaternions import quat2mat
from robotower.observation_base import CAMERAS, require


def transform(position, orientation):
    result = np.eye(4)
    result[:3, 3] = position
    # CameraManager uses intrinsic XYZ Euler rotations (URDF origins use
    # extrinsic xyz separately in RobotGeometry). Mixing these rotates wrists.
    result[:3, :3] = euler2mat(*np.deg2rad(orientation), axes="rxyz") if len(orientation) == 3 else quat2mat(orientation)
    return result


class RGBCapture:
    def __init__(self, camera_manager, feedback, output):
        self.manager, self.feedback, self.output = camera_manager, feedback, Path(output)
        require(tuple(camera_manager.camera_names[0]) == CAMERAS)
        self.calibration = {}
        for index, name in enumerate(CAMERAS):
            camera = camera_manager.cameras[0][index]
            cfg = camera_manager.camera_config[name].camera
            require(cfg.mesh == "pinhole")
            # These are static calibration parameters, read once before actions.
            K = np.asarray(camera.get_intrinsics_matrix(), dtype=float)
            require(tuple(camera.get_resolution()) == (640, 480))
            require(abs(K[0, 0] - K[1, 1]) < 1e-3)
            self.calibration[name] = {
                "intrinsic_matrix": K.tolist(),
                "mount_link": cfg.get("mount_link", None),
                "mount_position_m": list(cfg.pos), "mount_orientation": list(cfg.ori),
                "sensor_from_mount_convention": "USD_identity_to_optical_diag_1_minus1_minus1",
            }
        (self.output / "camera_calibration.json").write_text(json.dumps(self.calibration, indent=2) + "\n")

    def world_from_optical(self, name, state):
        cfg = self.calibration[name]
        mount = transform(cfg["mount_position_m"], cfg["mount_orientation"])
        if name != "cam_head":
            arm = "left_arm" if name == "cam_left_wrist" else "right_arm"
            robot = next(r for r in self.feedback.manager.robot_list if r.arm_name == arm)
            joints = dict(zip(robot.arm_joints_name, state["robot_joints"][arm], strict=True))
            joints.update(zip(robot.gripper_joints_name, state["robot_grippers"][arm], strict=True))
            link = cfg["mount_link"].split("/")[-1]
            mount = self.feedback.bases[arm] @ self.feedback.models[arm].poses(joints)[link] @ mount
        optical = np.diag([1., -1., -1., 1.])
        return mount @ optical

    def capture(self, tag, frames, state):
        from PIL import Image
        images, calibration = {}, {}
        require(len(frames) == 3)
        for index, (name, frame) in enumerate(zip(CAMERAS, frames, strict=True)):
            require(set(frame) == {"rgb"})
            K = self.calibration[name]["intrinsic_matrix"]
            require(np.allclose(self.manager.cameras[0][index].get_intrinsics_matrix(), K, atol=1e-8))
            rgb = np.asarray(frame["rgb"][0]["data"])[..., :3].astype(np.uint8)
            require(rgb.shape == (480, 640, 3))
            path = self.output / f"{tag}_{name}.png"
            Image.fromarray(rgb).save(path)
            images[name] = str(path.resolve())
            calibration[name] = {"intrinsic_matrix": K,
                "world_from_optical": self.world_from_optical(name, state).round(9).tolist()}
        return images, calibration
