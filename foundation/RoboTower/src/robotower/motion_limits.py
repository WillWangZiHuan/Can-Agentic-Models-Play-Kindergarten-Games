"""Declared software operating envelope, computed only from encoder/URDF data.

These are task operating limits, not claims about the X5 hardware rating.
Angles are continuous encoder radians. No modulo wrapping is permitted.
"""
import numpy as np

JOINT_LIMITS = np.deg2rad([[-90, 90], *[[-170, 170]] * 5])
MAX_SPEED = 1.5
MAX_TRAVEL = np.deg2rad(150)
TCP_BOUNDS = np.array([[-.65, -.45, .765], [.65, .55, 1.50]])
POLICY = {
    "version": "front-table-v1", "joint_limits_rad": JOINT_LIMITS.tolist(),
    "tcp_bounds_world_m": TCP_BOUNDS.tolist(), "max_joint_speed_rad_s": MAX_SPEED,
    "max_single_request_joint_travel_rad": float(MAX_TRAVEL),
    "tracking_tolerance_m": .02, "source": "declared_software_operating_limits",
    "measured_workspace_tolerance_m": .003, "measured_speed_stop_rad_s": 2.625,
    "joint_tracking_stop_rad": .35,
    "cartesian_planning": "collision_checked_IK_candidates_then_nearest_continuous_joint_goal_then_native_joint_path",
}


class MotionRejected(ValueError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class MotionGuard:
    def __init__(self, feedback):
        self.feedback = feedback
        self.robots = {r.arm_name: r for r in feedback.manager.robot_list}
        self.previous = None
        self.travel = {arm: np.zeros(6) for arm in self.robots}

    def begin(self):
        self.travel = {arm: np.zeros(6) for arm in self.robots}
        self.previous = None

    def tcp(self, arm, joints, gripper):
        robot = self.robots[arm]
        positions = dict(zip(robot.arm_joints_name, joints, strict=True))
        positions.update(zip(robot.gripper_joints_name, gripper, strict=True))
        wrist = self.feedback.bases[arm] @ self.feedback.models[arm].poses(positions)[robot.ee_link_name]
        return wrist[:3, 3] + self.feedback.biases[arm] * wrist[:3, 0]

    def target(self, tcp, tolerance=0.):
        tcp = np.asarray(tcp, dtype=float)
        if tcp.shape != (3,) or not np.isfinite(tcp).all() or np.any(tcp < TCP_BOUNDS[0] - tolerance) or np.any(tcp > TCP_BOUNDS[1] + tolerance):
            raise MotionRejected("workspace_rejected")

    def trajectory(self, arm, start, positions, velocities, gripper, dt=.004):
        q, v = np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float)
        if q.ndim != 2 or q.shape[1] != 6 or not len(q) or v.shape != q.shape or not np.isfinite(q).all() or not np.isfinite(v).all():
            raise MotionRejected("trajectory_rejected")
        full = np.vstack([start, q])
        if np.any(full < JOINT_LIMITS[:, 0] - 1e-5) or np.any(full > JOINT_LIMITS[:, 1] + 1e-5):
            raise MotionRejected("joint_limit_rejected")
        delta = np.diff(full, axis=0)
        if np.any(np.abs(delta).sum(axis=0) > MAX_TRAVEL):
            raise MotionRejected("joint_travel_rejected")
        if np.any(np.abs(v) > MAX_SPEED + 1e-3) or np.any(np.abs(delta) > MAX_SPEED * dt + .001):
            raise MotionRejected("speed_rejected")
        # Check the entire commanded path, not only its endpoint.
        for point in full:
            self.target(self.tcp(arm, point, gripper))
        return {"max_joint_travel_rad": float(np.abs(delta).sum(axis=0).max()),
                "max_sampled_speed_rad_s": float((np.abs(delta) / dt).max())}

    def measured(self, state, tick=None):
        for arm, q in state["robot_joints"].items():
            q = np.asarray(q)
            if not np.isfinite(q).all() or np.any(q < JOINT_LIMITS[:, 0] - .02) or np.any(q > JOINT_LIMITS[:, 1] + .02):
                raise MotionRejected("measured_limit_stop")
            self.target(state["robot_tcp"][arm]["position"], .003)
            if tick is not None and self.previous is not None and tick > self.previous[0]:
                delta = np.abs(q - self.previous[1][arm])
                self.travel[arm] += delta
                if np.any(delta / ((tick - self.previous[0]) * .004) > 2.625):
                    raise MotionRejected("measured_speed_stop")
                if np.any(self.travel[arm] > MAX_TRAVEL + .05):
                    raise MotionRejected("measured_travel_stop")
        if tick is not None:
            self.previous = (tick, {arm: np.asarray(q) for arm, q in state["robot_joints"].items()})
