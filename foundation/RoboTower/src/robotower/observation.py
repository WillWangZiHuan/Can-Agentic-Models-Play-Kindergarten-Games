"""Strict RGB-only front-workspace contract; no range measurements accepted."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from robotower import observation_base as core
from robotower.observation_base import ARMS, CAMERAS, BoundaryError, keys, require, vector
from robotower.motion_limits import POLICY

VERSION = "rgb-calibrated-pilot-v1"
IMAGE_LABELS = tuple(CAMERAS)
from robotower.protocol import VERSION as TASK_VERSION, INSTRUCTION, DEFAULT_BUDGET, EVALUATION_RULES, PROMPT_VERSION
from robotower.calibration import validate_robot_model

CALIBRATION = {**core.CALIBRATION, "motion": POLICY, "task": {"protocol": TASK_VERSION,
    "instruction": INSTRUCTION, "prompt_version": PROMPT_VERSION,
    "evaluation_rules": EVALUATION_RULES, "standard_budget": DEFAULT_BUDGET,
    "materials": {"block": 4, "bar": 2, "plate": 2, "ell": 2, "tee": 1}}}
PLANNING_STATUSES = ("success", "failed", "duration_exceeded", "workspace_rejected",
    "joint_limit_rejected", "joint_travel_rejected", "speed_rejected", "trajectory_rejected",
    "measured_limit_stop", "measured_speed_stop", "measured_travel_stop", "velocity_command_rejected", "tracking_failed")


def validate(payload, *, wire=False):
    keys(payload, ("contract", "event", "state", "control_template", "cameras", "calibration", "camera_calibration"),
         ("images", "feedback", "request_delivery", "robot_model"))
    require(payload["contract"] == VERSION and payload["calibration"] == CALIBRATION)
    if payload["event"] == "ready":
        require("robot_model" in payload)
    if "robot_model" in payload:
        validate_robot_model(payload["robot_model"])
    # Reuse the common encoder/control validator, without accepting a legacy
    # envelope at this boundary. No hidden fields are copied or filtered away.
    common = {k: payload[k] for k in ("event", "state", "control_template", "cameras")}
    common.update(contract=core.VERSION, calibration=core.CALIBRATION)
    if "request_delivery" in payload:
        common["request_delivery"] = payload["request_delivery"]
    core.validate(common)
    keys(payload["camera_calibration"], CAMERAS)
    for sensor in payload["camera_calibration"].values():
        keys(sensor, ("intrinsic_matrix", "world_from_optical"))
        for key, rows, columns in (("intrinsic_matrix", 3, 3), ("world_from_optical", 4, 4)):
            require(type(sensor[key]) is list and len(sensor[key]) == rows)
            for row in sensor[key]: vector(row, columns)
        K, T = np.asarray(sensor["intrinsic_matrix"]), np.asarray(sensor["world_from_optical"])
        require(K[0, 0] > 0 and K[1, 1] > 0 and np.allclose(K[2], [0, 0, 1]))
        require(np.allclose(T[3], [0, 0, 0, 1]) and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6))
    if "feedback" in payload:
        feedback = payload["feedback"]
        keys(feedback, ("executed",), ("planning_status", "error", "wrist_tracking_error_m"))
        require(type(feedback["executed"]) is bool)
        if "planning_status" in feedback: require(feedback["planning_status"] in PLANNING_STATUSES)
        if "error" in feedback: require(feedback["error"] == "invalid_request")
        if "wrist_tracking_error_m" in feedback:
            value = feedback["wrist_tracking_error_m"]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    if wire:
        require("images" in payload)
        keys(payload["images"], IMAGE_LABELS)
        for path in payload["images"].values(): require(type(path) is str and Path(path).suffix == ".png")
    else:
        require("images" not in payload)
    return payload


def packet(event, state, control, images, camera_calibration, feedback=None, robot_model=None):
    result = {"contract": VERSION, "event": event, "state": state, "control_template": control,
              "images": images, "cameras": list(CAMERAS), "calibration": CALIBRATION,
              "camera_calibration": camera_calibration}
    if robot_model is not None: result["robot_model"] = robot_model
    if feedback: result["feedback"] = feedback
    return validate(result, wire=True)


def model_text(response):
    validate(response, wire=True)
    return json.dumps({k: v for k, v in response.items() if k != "images"}, ensure_ascii=False, allow_nan=False, sort_keys=True)


def validate_mcp(result):
    require(not result.get("isError", False))
    blocks = result.get("content")
    require(type(blocks) is list and len(blocks) == 1 + 2 * len(IMAGE_LABELS))
    require(blocks[0].get("type") == "text")
    try: validate(json.loads(blocks[0]["text"]))
    except (ValueError, KeyError, TypeError): raise BoundaryError() from None
    for index, name in enumerate(IMAGE_LABELS):
        label, image = blocks[1 + 2 * index:3 + 2 * index]
        require(label.get("type") == "text" and label.get("text") == name)
        require(image.get("type") == "image" and image.get("mimeType") == "image/png")
    return result


def save_manifest(output, robot_provenance):
    core.save_manifest(output, robot_provenance)
    output = Path(output)
    manifest = json.loads((output / "observation_contract.json").read_text())
    manifest.update(contract=VERSION, calibration=CALIBRATION)
    for name in ("env.camera_manager.camera_manager", "env.camera_manager.capture.tiled_capture_manager",
                 "env.camera_manager.capture.camera_view", "env_cfg.camera.template", "utils.rotations"):
        source = Path(sys.modules[name].__file__)
        data = source.read_bytes()
        relative = "native/" + name.replace(".", "/") + ".py"
        destination = output / "observation_source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        manifest["source_sha256"][relative] = hashlib.sha256(data).hexdigest()
    for folder in (Path(__file__).parent, Path(__file__).parents[1] / "agent"):
        for source in folder.glob("*.py"):
            data = source.read_bytes()
            relative = "robotower_code/" + folder.name + "/" + source.name
            destination = output / "observation_source" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            manifest["source_sha256"][relative] = hashlib.sha256(data).hexdigest()
    (output / "observation_contract.json").write_text(json.dumps(manifest, indent=2) + "\n")
