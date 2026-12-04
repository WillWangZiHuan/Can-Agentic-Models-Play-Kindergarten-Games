"""Strict task-aware RGB envelope; truth and evaluator state are never inputs."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
from robotower import observation_base as sensors
from robotower.calibration import validate_robot_model
from robotower.motion_limits import POLICY
from robotower.observation import PLANNING_STATUSES
from robotower.observation_base import CAMERAS, keys, require, vector

from .protocol import public_task

VERSION = "tabletop-rgb-calibrated-v1"


def calibration(task, budget, *, curling_mode=None, curling_score_version=None):
    return {**deepcopy(sensors.CALIBRATION), "motion": deepcopy(POLICY),
            "task": public_task(task, budget, curling_mode=curling_mode, curling_score_version=curling_score_version)}


def validate(payload, task, budget, *, curling_mode=None, curling_score_version=None):
    keys(payload, ("contract", "event", "state", "control_template", "cameras", "calibration",
                   "camera_calibration", "images"), ("feedback", "robot_model"))
    require(payload["contract"] == VERSION and payload["calibration"] == calibration(
        task, budget, curling_mode=curling_mode, curling_score_version=curling_score_version))
    # Reuse the foundation's sensor/control validation, not its tower-specific task envelope.
    sensors.validate({**{k: payload[k] for k in ("event", "state", "control_template", "cameras", "images")},
                      "contract": sensors.VERSION, "calibration": sensors.CALIBRATION}, wire=True)
    require(payload["state"]["interactions"] <= budget)
    require(payload["state"]["remaining_budget"] == budget - payload["state"]["interactions"])
    if payload["event"] == "ready":
        require("robot_model" in payload)
    if "robot_model" in payload:
        validate_robot_model(payload["robot_model"])
    keys(payload["camera_calibration"], CAMERAS)
    for sensor in payload["camera_calibration"].values():
        keys(sensor, ("intrinsic_matrix", "world_from_optical"))
        for name, rows, columns in (("intrinsic_matrix", 3, 3), ("world_from_optical", 4, 4)):
            require(type(sensor[name]) is list and len(sensor[name]) == rows)
            for row in sensor[name]:
                vector(row, columns)
        k, t = np.asarray(sensor["intrinsic_matrix"]), np.asarray(sensor["world_from_optical"])
        require(k[0, 0] > 0 and k[1, 1] > 0 and np.allclose(k[2], [0, 0, 1]))
        require(np.allclose(t[3], [0, 0, 0, 1]) and
                np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6) and
                abs(np.linalg.det(t[:3, :3]) - 1) < 1e-6)
    if "feedback" in payload:
        feedback = payload["feedback"]
        keys(feedback, ("executed",), ("planning_status", "error", "wrist_tracking_error_m"))
        require(type(feedback["executed"]) is bool)
        if "planning_status" in feedback:
            require(feedback["planning_status"] in PLANNING_STATUSES)
        if "error" in feedback:
            require(feedback["error"] == "invalid_request")
        if "wrist_tracking_error_m" in feedback:
            value = feedback["wrist_tracking_error_m"]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    for path in payload["images"].values():
        require(Path(path).suffix == ".png")
    return payload


def packet(task, budget, event, state, control, images, camera_calibration, feedback=None, robot_model=None):
    payload = {"contract": VERSION, "event": event, "state": state, "control_template": control,
               "cameras": list(CAMERAS), "calibration": calibration(task, budget),
               "images": images, "camera_calibration": camera_calibration}
    if feedback is not None and feedback != {}:
        payload["feedback"] = feedback
    if robot_model is not None:
        payload["robot_model"] = robot_model
    return validate(payload, task, budget)


def model_text(payload, task, budget, *, curling_mode=None):
    validate(payload, task, budget, curling_mode=curling_mode)
    return json.dumps({k: v for k, v in payload.items() if k != "images"}, ensure_ascii=False,
                      allow_nan=False, sort_keys=True)
