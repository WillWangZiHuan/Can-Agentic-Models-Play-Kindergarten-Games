"""Declared installation calibration; never read task-object state here."""
import numpy as np

TABLE = {
    "size_m": [1.4, 1.1, 0.05],
    "center_world_m": [0., -0.05, 0.74],
    "orientation_wxyz": [1., 0., 0., 0.],
    "top_z_m": 0.765,
    "xy_bounds_m": [[-0.7, -0.6], [0.7, 0.5]],
    "planner_collision_size_m": [3., 3., 0.05],
    "planner_geometry": "conservative_extended_horizontal_slab_at_same_top_height",
    "source": "predeclared_fixed_installation; ideal_simulation_calibration",
    "hardware_validated": False,
}
FRAMES = {
    "world": "fixed installation origin; +X from left arm toward right arm; +Y forward into table; +Z up",
    "length_unit": "metre", "joint_angle_unit": "radian",
    "orientation": "scalar_first_quaternion_wxyz",
    "camera_optical": "X_right_Y_down_Z_forward",
    "pixel": "u_right_v_down; image origin at top left; resolution 640x480",
    "camera_transform": "p_world = world_from_optical @ p_optical_homogeneous",
    "robot_transform": "parent_from_joint maps joint frame into parent link frame",
    "camera_model": "ideal_pinhole; zero_distortion; no_added_noise_or_latency",
}


def validate_table(table):
    """Reject an asset/calibration mismatch before an episode can start."""
    for field, declared in (("scale", TABLE["size_m"]),
                            ("default_pos", TABLE["center_world_m"]),
                            ("default_ori", TABLE["orientation_wxyz"])):
        value = np.asarray(table[field], dtype=float)
        if value.shape != np.asarray(declared).shape or not np.allclose(value, declared, atol=1e-9, rtol=0):
            raise ValueError("Fixed table asset does not match declared calibration")


def validate_robot_model(model):
    # Import at call time to avoid a calibration/contract import cycle.
    from robotower.observation_base import ARMS, keys, vector, require
    keys(model, ARMS)
    for arm in model.values():
        keys(arm, ("urdf_sha256", "base_pose", "tcp_bias_m", "ee_link",
                   "arm_joint_names", "gripper_joint_names", "root_link", "joints"))
        digest = arm["urdf_sha256"]
        require(type(digest) is str and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest))
        vector(arm["base_pose"], 7)
        require(abs(np.linalg.norm(arm["base_pose"][3:]) - 1.) < .002)
        require(arm["tcp_bias_m"] == .145)
        for key in ("ee_link", "root_link"):
            require(type(arm[key]) is str and bool(arm[key]))
        for key, count in (("arm_joint_names", 6), ("gripper_joint_names", 2)):
            require(type(arm[key]) is list and len(arm[key]) == count)
            require(all(type(n) is str and n for n in arm[key]))
        require(type(arm["joints"]) is list and bool(arm["joints"]))
        for joint in arm["joints"]:
            keys(joint, ("name", "type", "parent", "child", "parent_from_joint", "axis"))
            require(joint["type"] in ("fixed", "revolute", "continuous", "prismatic"))
            for key in ("name", "parent", "child"):
                require(type(joint[key]) is str and bool(joint[key]))
            vector(joint["axis"], 3)
            matrix = joint["parent_from_joint"]
            require(type(matrix) is list and len(matrix) == 4)
            for row in matrix: vector(row, 4)
            transform = np.asarray(matrix)
            require(np.allclose(transform[3], [0, 0, 0, 1]))
            require(np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6))
