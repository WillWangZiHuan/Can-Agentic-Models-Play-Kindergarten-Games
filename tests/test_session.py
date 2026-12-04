"""Real session, protocol, serialization and scoring with synthetic physics only."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from agentbenchmark.contacts import audit_contacts
from agentbenchmark.evaluation import Frame, load_trace
from agentbenchmark.observation import packet, validate, model_text
from agentbenchmark.protocol import Episode
from agentbenchmark.scenes import build
from agentbenchmark.session import Session
from agentbenchmark.trajectory import tabletop_frame

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("foundation_boundary_fixture", ROOT / "foundation/RoboTower/tests/test_boundary.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class PhysicsFixture:
    """No simulated dynamics: fixtures exercise transport/lifecycle, not grasp success."""
    dt = .1

    def __init__(self, task, budget=3):
        self.task_scene, self.episode = build(task), Episode(budget)
        self.poses = {b.name: [*b.position, *b.q] for b in self.task_scene.bodies}
        self.physics_observer = None
        self.executions = 0
        self.trigger_count = 0
        self.contacts = []
        self.bad_feedback = self.fail_after_step = False

    def capture_frame(self, tick):
        return Frame(tick * self.dt, deepcopy(self.poses), [[[2, 2, 2], [3, 3, 3]]])

    def record_contacts(self, tick):
        self.contacts.append({"tick": tick, "monitor_ready": True, "pairs": []})

    def execute(self, request):
        self.executions += 1
        self.episode.physics_steps += 1
        self.physics_observer()
        if self.fail_after_step:
            raise RuntimeError("Injected loss after physical execution")
        return {"executed": True}

    def observe(self, event, feedback=None):
        base = fixture.response()
        state = base["state"]
        state.update(status=self.episode.status, physics_steps=self.episode.physics_steps,
                     interactions=self.episode.used, remaining_budget=self.episode.budget - self.episode.used)
        result = packet(self.task_scene.task, self.episode.budget, event, state, base["control_template"],
                        base["images"], base["camera_calibration"], feedback,
                        base["robot_model"] if event == "ready" else None)
        if self.bad_feedback:
            result["state"]["object_poses"] = self.poses
        return result

    def advance_evaluation(self, steps):
        for _ in range(steps):
            self.physics_observer()

    def trigger_domino(self):
        self.trigger_count += 1
        self.advance_evaluation(1)

    def audit_contacts(self, trace):
        return audit_contacts(self.task_scene, self.contacts, len(trace.frames),
                              round(trace.decision_end / self.dt),
                              None if trace.trigger_time is None else round(trace.trigger_time / self.dt), dt=self.dt)


@pytest.mark.parametrize("task", ["tower", "jenga", "cantilever", "rods", "rocker", "domino"])
def test_all_tasks_request_trace_score_roundtrip(task, tmp_path):
    backend = PhysicsFixture(task)
    session = Session(backend, tmp_path, "synthetic_fixture", lambda reply: None)
    try:
        ready = session.start()
        assert ready["calibration"]["task"]["task"] == task
        assert ready["calibration"]["task"]["budget"] == 3
        bad = session.request('{"op":"teleport","truth":[1,2,3]}')
        assert bad["feedback"] == {"executed": False, "error": "invalid_request"}
        assert backend.executions == 0 and backend.episode.used == 1
        session.request('{"op":"wait","physics_steps":1}')
        terminal = session.request('{"op":"submit","reason":"fixture complete"}')
        assert backend.episode.status == "submitted" and session.completed
        assert backend.executions == 1
        assert "score" not in terminal and "contacts" not in terminal["state"]
        trace = load_trace(tmp_path / "trace.json")
        trace.validate(backend.task_scene)
        assert trace.decision_end == pytest.approx(.1)
        assert trace.frames[-1].t - trace.decision_end >= 3
        assert backend.trigger_count == (task == "domino")
        result = json.loads((tmp_path / "score.json").read_text())
        assert result["trace_source"] == "synthetic_fixture" and not result["native_task_accepted"]
        with pytest.raises(RuntimeError):
            session.request('{"op":"wait"}')
    finally:
        session.close()


def test_observe_counts_request_without_execution_feedback(tmp_path):
    backend = PhysicsFixture("tower", 2)
    session = Session(backend, tmp_path, "synthetic_fixture", lambda reply: None)
    try:
        session.start()
        reply = session.request('{"op":"observe"}')
        assert "feedback" not in reply
        assert reply["state"]["interactions"] == 1
        assert backend.executions == backend.episode.physics_steps == 0
        session.request('{"op":"submit","reason":"observation checked"}')
        assert session.completed
    finally:
        session.close()


def test_budget_exhaustion_and_invalid_last_request_finalize_once(tmp_path):
    backend = PhysicsFixture("rods", 1)
    session = Session(backend, tmp_path, "synthetic_fixture", lambda reply: None)
    try:
        session.start()
        result = session.request("not json")
        assert result["state"]["status"] == "budget_exhausted"
        assert result["feedback"]["error"] == "invalid_request"
        assert backend.executions == 0 and session.completed
    finally:
        session.close()


@pytest.mark.parametrize("failure", ["during_action", "observation_leak"])
def test_partial_action_failure_retains_pending_without_replay(failure, tmp_path):
    backend = PhysicsFixture("rods")
    session = Session(backend, tmp_path, "synthetic_fixture", lambda reply: None)
    try:
        session.start()
        backend.fail_after_step = failure == "during_action"
        backend.bad_feedback = failure == "observation_leak"
        with pytest.raises((RuntimeError, ValueError)):
            session.request('{"op":"wait"}')
        assert backend.executions == 1 and backend.episode.status == "interrupted"
        assert session.pending.exists()
        assert not (tmp_path / "score.json").exists()
        with pytest.raises(RuntimeError):
            session.request('{"op":"wait"}')
        assert backend.executions == 1
    finally:
        session.close()


def test_eof_retains_trace_but_not_score(tmp_path):
    backend = PhysicsFixture("rods")
    session = Session(backend, tmp_path, "synthetic_fixture", lambda reply: None)
    session.start()
    session.close()
    assert json.loads((tmp_path / "episode.json").read_text())["status"] == "interrupted"
    assert (tmp_path / "physics_frames.jsonl").is_file()
    assert not (tmp_path / "score.json").exists()


def test_broken_reply_transport_keeps_unconfirmed_action(tmp_path):
    backend = PhysicsFixture("rods")
    sent = []
    def send(reply):
        if sent:
            raise BrokenPipeError("reply channel closed")
        sent.append(json.dumps(reply,allow_nan=False))
    session = Session(backend,tmp_path,"synthetic_fixture",send)
    try:
        session.start()
        with pytest.raises(BrokenPipeError):
            session.request('{"op":"wait"}')
        assert session.pending.exists() and backend.executions==1
        assert backend.episode.status=='interrupted'
    finally:
        session.close()


def test_hidden_truth_cannot_change_public_envelope():
    backend = PhysicsFixture("rods")
    before = model_text(backend.observe("ready"), "rods", 3)
    backend.poses["ball_00"][2] += 123
    backend.task_scene.mapping()["ball_00"].density *= 100
    after = model_text(backend.observe("ready"), "rods", 3)
    assert before == after


@pytest.mark.parametrize("location", ["envelope", "state", "feedback", "camera", "task"])
def test_rejects_hidden_fields_at_all_public_boundaries(location):
    value = PhysicsFixture("rods").observe("ready")
    if location == "envelope": value["score"] = 1
    elif location == "state": value["state"]["object_poses"] = {}
    elif location == "feedback": value["feedback"] = {"executed": True, "grasp_success": True}
    elif location == "camera": value["camera_calibration"]["cam_head"]["segmentation"] = []
    else: value["calibration"]["task"]["hidden_mass"] = 1
    with pytest.raises(ValueError):
        validate(value, "rods", 3)


def test_world_to_tabletop_translates_every_field_once():
    poses = {"a": [1., 2., 3., 1., 0., 0., 0.]}
    boxes = [[[0., 1., 2.], [3., 4., 5.]]]
    frame = tabletop_frame(2, .004, poses, boxes, .765)
    assert frame.poses["a"][2] == pytest.approx(2.235)
    assert frame.robot_boxes[0][0][2] == pytest.approx(1.235)
    assert poses["a"][2] == 3 and boxes[0][0][2] == 2
    assert frame.t == .008


def test_missing_physics_tick_prevents_score(tmp_path):
    backend = PhysicsFixture("rods")
    session = Session(backend, tmp_path, "synthetic_fixture", lambda reply: None)
    try:
        session.start()
        with pytest.raises(ValueError):
            session.recorder.append(2, backend.capture_frame(2))
        assert not (tmp_path / "score.json").exists()
    finally:
        session.close()


@pytest.mark.parametrize("task,pairs,rule", [
    ("rods", [["robot:left", "ball_00"]], "direct_ball_contact"),
    ("rocker", [["robot:right", "deck"]], "platform_bracing"),
    ("jenga", [["robot:left", "jenga_01_01"], ["robot:right", "jenga_02_01"]], "multiple_blocks_directly_supported"),
])
def test_native_contact_rules_have_targeted_counterexamples(task, pairs, rule):
    scene = build(task)
    if task == "jenga":
        names = [b.name for b in scene.bodies if b.role == "material"]
        pairs[0][1], pairs[1][1] = names[:2]
    rows = [{"tick": 0, "monitor_ready": True, "pairs": pairs}]
    report = audit_contacts(scene, rows, 1, 0)
    assert any(v["rule"] == rule for v in report["violations"])
    with pytest.raises(ValueError):
        audit_contacts(scene, [], 1, 0)


def test_domino_trigger_must_only_touch_first_after_decision():
    scene = build("domino")
    rows = [{"tick": i, "monitor_ready": True, "pairs": []} for i in range(3)]
    rows[1]["pairs"] = [["trigger", "domino_00"]]
    assert not audit_contacts(scene, rows, 3, 0, 1)["violations"]
    rows[2]["pairs"] = [["trigger", "domino_01"]]
    assert audit_contacts(scene, rows, 3, 0, 1)["violations"]
