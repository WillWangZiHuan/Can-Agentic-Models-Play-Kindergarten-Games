"""Evaluator-only native diagnostics; no output from this module enters the tool.

Explicit acceptance instrumentation compares encoder FK with rigid-link poses.
It neither changes control requests nor changes the sensor response.
"""
import json
import math
import numpy as np
from transforms3d.quaternions import quat2mat


def write_native_audit(spatial, path, tag):
    state = spatial.feedback.read()
    rows = {}
    for name, robot in spatial.robots.items():
        native = spatial.manager.get_real_endpose(robot)[0]
        native_tcp = native[:3] + float(robot.gripper_bias) * quat2mat(native[3:])[:, 0]
        observed = state["robot_tcp"][name]
        position_error = float(np.linalg.norm(native_tcp - observed["position"]))
        relative = quat2mat(native[3:]).T @ quat2mat(observed["orientation_wxyz"])
        angle_error = math.acos(float(np.clip((np.trace(relative)-1)/2, -1, 1)))
        scene = spatial.manager.planner[robot.robot_name].scene_model
        table_only = set(scene) == {"cuboid"} and set(scene["cuboid"]) == {"table"}
        rows[name] = {"native_tcp_position": native_tcp.tolist(),
                      "native_orientation_wxyz": native[3:].tolist(),
                      "observed_tcp": observed, "position_error_m": position_error, "orientation_error_rad": angle_error,
                      "planner_scene": scene, "planner_table_only": table_only,
                      "passed": position_error <= .001 and angle_error <= math.radians(.1) and table_only}
    with path.open("a") as stream:
        stream.write(json.dumps({"tag": tag, "evaluator_only": True, "arms": rows,
                                 "passed": all(row["passed"] for row in rows.values())}) + "\n")
