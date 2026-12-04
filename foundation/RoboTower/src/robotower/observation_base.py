"""The sensor-only wire contract shared by simulator, MCP and API clients.

This module never accepts an environment snapshot. Unknown fields fail closed.
Researcher logs and image filenames are transport data, not model input.
"""
import json
import hashlib
import math
import sys
from pathlib import Path

VERSION = "rgb-proprio-v1"
ARMS = ("left_arm", "right_arm")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CONTROLS = tuple(name + "_joint_state" for name in (*ARMS, "left_ee", "right_ee"))
STATUSES = ("running", "submitted", "budget_exhausted", "interrupted")
from robotower.calibration import TABLE, FRAMES

CALIBRATION = {
    "table": TABLE,
    "frames": FRAMES,
    "tabletop_z_m": 0.765,
    "planner_tabletop_z_m": 0.765,
    "dt_seconds": 0.004,
    "rgb_frequency_hz": 25,
    "tcp_offset_local_x_m": 0.145,
    "proprioception": "ideal_joint_encoders; TCP=URDF_FK; fixed_calibrated_base",
    "rgb": "native_unannotated_RGB; no_added_noise; synchronized_at_reply",
}


class BoundaryError(ValueError):
    def __init__(self):
        # Never interpolate rejected simulator data into a tool error.
        super().__init__("Observation contract rejected; operator inspection required")


def require(condition):
    if not condition:
        raise BoundaryError()


def keys(value, required, optional=()):
    require(type(value) is dict)
    require(set(required) <= set(value) <= set(required) | set(optional))


def vector(value, size=None):
    require(type(value) is list and (size is None or len(value) == size))
    require(bool(value) and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def validate(payload, *, wire=False):
    keys(payload, ("contract", "event", "state", "control_template", "cameras", "calibration"),
         ("images", "feedback", "request_delivery"))
    require(payload["contract"] == VERSION)
    require(payload["event"] in ("ready", "result", "request_error"))
    require(payload["cameras"] == list(CAMERAS))
    require(payload["calibration"] == CALIBRATION)
    if "request_delivery" in payload:
        require(payload["request_delivery"] == "previous_response_recovered_current_not_sent")
    state = payload["state"]
    keys(state, ("robot_joints", "robot_grippers", "robot_tcp", "status"),
         ("interactions", "physics_steps", "actions", "resets", "remaining_budget"))
    require(state["status"] in STATUSES)
    for field, size in (("robot_joints", 6), ("robot_grippers", 2)):
        keys(state[field], ARMS)
        for values in state[field].values():
            vector(values, size)
    keys(state["robot_tcp"], ARMS)
    for pose in state["robot_tcp"].values():
        keys(pose, ("position", "orientation_wxyz", "base_position", "gripper_joints"))
        for name, size in (("position", 3), ("orientation_wxyz", 4), ("base_position", 3), ("gripper_joints", 2)):
            vector(pose[name], size)
    for name in ("interactions", "physics_steps", "actions", "resets", "remaining_budget"):
        if name in state:
            value = state[name]
            require((name == "remaining_budget" and value is None) or (type(value) is int and value >= 0))
    keys(payload["control_template"], CONTROLS)
    for name, target in payload["control_template"].items():
        keys(target, ("position",), ("velocity",))
        for values in target.values():
            vector(values, 6 if name.endswith("arm_joint_state") else 2)
    if "feedback" in payload:
        feedback = payload["feedback"]
        keys(feedback, ("executed",), ("planning_status", "error", "wrist_tracking_error_m"))
        require(type(feedback["executed"]) is bool)
        if "planning_status" in feedback:
            require(feedback["planning_status"] in ("success", "failed", "duration_exceeded"))
        if "error" in feedback:
            require(feedback["error"] == "invalid_request")
        if "wrist_tracking_error_m" in feedback:
            value = feedback["wrist_tracking_error_m"]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    if wire:
        require("images" in payload)
        keys(payload["images"], CAMERAS)
        for value in payload["images"].values():
            require(type(value) is str and Path(value).suffix == ".png")
    else:
        require("images" not in payload)
    return payload


def packet(event, state, control, images, feedback=None):
    value = {"contract": VERSION, "event": event, "state": state,
             "control_template": control, "images": images,
             "cameras": list(CAMERAS), "calibration": dict(CALIBRATION)}
    if feedback:
        value["feedback"] = feedback
    return validate(value, wire=True)


def model_text(response):
    validate(response, wire=True)
    return json.dumps({k: v for k, v in response.items() if k != "images"},
                      ensure_ascii=False, allow_nan=False, sort_keys=True)


def save_manifest(output, robot_provenance):
    """Researcher evidence: freeze the actual shared contract implementation."""
    output = Path(output)
    frozen = output / "observation_source"
    frozen.mkdir()
    hashes = {}
    for source in Path(__file__).parent.glob("*.py"):
        data = source.read_bytes()
        (frozen / source.name).write_bytes(data)
        hashes[source.name] = hashlib.sha256(data).hexdigest()
    # Freeze the loaded decision-path dependencies, not guessed deployment paths.
    for name in ("env.environment.task_env", "env.robot_manager.robot_manager",
                 "env.robot_manager.control_manager", "env.planner_manager.curobo_planner",
                 "env.camera_manager.capture.render_sync"):
        source = Path(sys.modules[name].__file__)
        data = source.read_bytes()
        relative = "native/" + name.replace(".", "/") + ".py"
        destination = frozen / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        hashes[relative] = hashlib.sha256(data).hexdigest()
    (output / "observation_contract.json").write_text(json.dumps({
        "contract": VERSION, "cameras": CAMERAS, "calibration": CALIBRATION,
        "robot_calibration": robot_provenance, "source_sha256": hashes,
        "native_end_to_end_acceptance": "pending",
        "real_hardware_validation": "not_tested",
    }, indent=2) + "\n")


def validate_mcp(result):
    """Validate exactly one envelope and the three ordered RGB attachments."""
    require(not result.get("isError", False))
    blocks = result.get("content")
    require(type(blocks) is list and len(blocks) == 7)
    require(blocks[0].get("type") == "text")
    try:
        validate(json.loads(blocks[0]["text"]))
    except (ValueError, KeyError, TypeError):
        raise BoundaryError() from None
    for index, camera in enumerate(CAMERAS):
        label, image = blocks[1 + index * 2:3 + index * 2]
        require(label.get("type") == "text" and label.get("text") == camera)
        require(image.get("type") == "image" and image.get("mimeType") == "image/png")
    return result
