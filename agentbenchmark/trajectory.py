"""Evaluator-only continuous recording, with a lossless existing-score export."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .evaluation import Frame, Trace, validate_frame


def tabletop_frame(tick, dt, world_poses, world_robot_boxes, tabletop_z):
    """One explicit translation, including fixtures and every robot link."""
    if type(tick) is not int or tick < 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid physics clock")
    if not np.isfinite(tabletop_z):
        raise ValueError("Invalid tabletop height")
    offset = np.array([0., 0., tabletop_z])
    poses = {}
    for name, value in world_poses.items():
        pose = np.array(value, dtype=float, copy=True)
        if pose.shape != (7,):
            raise ValueError("Invalid native pose")
        pose[:3] -= offset
        poses[name] = pose.tolist()
    boxes = [(np.asarray(box, dtype=float) - offset).tolist() for box in world_robot_boxes]
    return Frame(tick * dt, poses, boxes)


class TrajectoryRecorder:
    def __init__(self, directory, scene, dt, source):
        if source not in ("native_capture", "synthetic_fixture") or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid trace source or dt")
        self.directory, self.scene, self.dt, self.source = Path(directory), scene, dt, source
        self.stream = (self.directory / "physics_frames.jsonl").open("x")
        self.count = 0
        self.decision_tick = self.trigger_tick = None

    def append(self, tick, frame):
        if type(tick) is not int or tick != self.count or abs(frame.t - tick * self.dt) > 1e-9:
            raise ValueError("Duplicate or missing physics tick")
        validate_frame(self.scene, frame)
        self.stream.write(json.dumps(asdict(frame), allow_nan=False) + "\n")
        self.stream.flush()
        self.count += 1

    def decision_end(self):
        if self.decision_tick is not None or not self.count:
            raise ValueError("Decision boundary already set or no initial frame")
        self.decision_tick = self.count - 1

    def trigger(self):
        # The next step is the first step affected by the mechanical trigger.
        if self.decision_tick is None or self.trigger_tick is not None:
            raise ValueError("Trigger requires one terminal decision")
        self.trigger_tick = self.count

    def finish(self):
        if self.decision_tick is None:
            raise ValueError("Interrupted recording cannot produce a terminal score")
        self.stream.flush()
        frames = [Frame(**json.loads(line)) for line in (self.directory / "physics_frames.jsonl").open()]
        trace = Trace(frames, self.decision_tick * self.dt, self.dt, self.source,
                      None if self.trigger_tick is None else self.trigger_tick * self.dt)
        trace.validate(self.scene)
        data = {"schema": "tabletop-trace-v1", **asdict(trace)}
        with (self.directory / "trace.json").open("x") as target:
            json.dump(data, target, allow_nan=False)
            target.write("\n")
        digest = hashlib.sha256((self.directory / "trace.json").read_bytes()).hexdigest()
        with (self.directory / "trace_manifest.json").open("x") as target:
            json.dump({"source": self.source, "frames": self.count, "dt": self.dt,
                       "trace_sha256": digest, "decision_tick": self.decision_tick,
                       "trigger_tick": self.trigger_tick, "native_task_accepted": False}, target, indent=2)
        return trace

    def close(self):
        self.stream.close()
