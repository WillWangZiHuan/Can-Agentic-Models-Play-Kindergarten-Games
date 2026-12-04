"""Execute native adapter methods against explicit CPU fixtures; no PhysX claim."""
import ast
import gzip
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from agentbenchmark.contacts import NativeContacts

ROOT = Path(__file__).resolve().parents[1]


def test_passive_runtime_binding_preserves_allocated_gpu(monkeypatch):
    from robotower import cli, gpu_binding
    spec=importlib.util.spec_from_file_location('passive_entry',ROOT/'scripts/native_scene_smoke.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(cli,'inspect_runtime',lambda root:{'passed':True})
    binding={'vulkan_renderer_ordinal':3,'cuda_device':'cuda:0','gpu_uuid':'test-allocated'}
    monkeypatch.setattr(gpu_binding,'allocated_renderer',lambda:binding)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','5')
    config,report=module.native_launch_config(True)
    assert config['active_gpu']==3 and config['physics_gpu']==0
    assert config['multi_gpu'] is False and config['max_gpu_count']==1
    import os
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5'
    assert report['gpu_binding'] is binding
    monkeypatch.setattr(cli,'inspect_runtime',lambda root:{'passed':False})
    with pytest.raises(RuntimeError,match='preflight failed'):
        module.native_launch_config(True)


def test_contact_lifecycle_keeps_other_colliders_and_sleeping_pairs(monkeypatch):
    # A block may have several colliders. Losing one must not erase the others.
    import pxr
    monkeypatch.setattr(pxr, "PhysicsSchemaTools", SimpleNamespace(intToSdfPath=lambda value: value), raising=False)
    # Names and values match the installed Isaac Sim 5.1 _physx.pyi binding.
    event = SimpleNamespace(CONTACT_FOUND=0, CONTACT_PERSIST=2, CONTACT_LOST=1)
    monkeypatch.setitem(sys.modules, "omni.physx.bindings._physx", SimpleNamespace(ContactEventType=event))
    recorder = NativeContacts.__new__(NativeContacts)
    recorder.scene_prefix = None
    recorder.actor_names = {"/r": "robot:left", "/ball": "ball_00"}
    recorder.active, recorder.error, recorder.events_seen = {}, None, 0
    recorder.events = []
    recorder.stream = io.StringIO()

    def header(kind, collider):
        return SimpleNamespace(type=kind, actor0="/r", actor1="/ball", collider0="/r/pad", collider1=collider,
                               contact_data_offset=0,num_contact_data=1)

    point=SimpleNamespace(separation=0.,impulse=[0,0,0],position=[0,0,0],normal=[0,0,1])

    recorder.scene_prefix = "/slot_1/"
    foreign = header(event.CONTACT_FOUND, "/slot_10/ball/b")
    foreign.actor0, foreign.actor1 = "/slot_10/r", "/slot_10/ball"
    recorder._callback([foreign], [point])
    assert recorder.events == [] and recorder.error is None
    foreign.actor1 = "/slot_1/ball"
    recorder._callback([foreign], [point])
    assert "crosses episode scenes" in str(recorder.error)
    recorder.scene_prefix, recorder.error = None, None

    recorder._callback([header(event.CONTACT_FOUND, "/ball/a"), header(event.CONTACT_FOUND, "/ball/b")], [point])
    recorder._callback([header(event.CONTACT_PERSIST, "/ball/b")], [point])
    assert recorder.events[-1]["event"] == "persists"
    recorder._callback([header(event.CONTACT_LOST, "/ball/a")], [])
    recorder.record(0)
    recorder._callback([], [])  # sleeping body: no new event does not mean separation
    recorder.record(1)
    recorder._callback([header(event.CONTACT_LOST, "/ball/b")], [])
    recorder.record(2)
    rows = [json.loads(line) for line in recorder.stream.getvalue().splitlines()]
    assert rows[0]["pairs"] == rows[1]["pairs"] == [["ball_00", "robot:left"]]
    assert rows[2]["pairs"] == []
    point.separation=.0004
    recorder._callback([header(event.CONTACT_FOUND,"/ball/near")],[point])
    recorder.record(3)
    assert json.loads(recorder.stream.getvalue().splitlines()[-1])["pairs"]==[]
    recorder._callback([header(999, "/ball/a")], [])
    with pytest.raises(RuntimeError, match="callback failed"):
        recorder.record(4)


def test_trigger_moves_only_evaluator_actuator_on_one_bounded_stroke(tmp_path):
    tree = ast.parse((ROOT / "agentbenchmark/native.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "trigger_domino")
    namespace = {"np": np, "json": json}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "native.trigger_domino", "exec"), namespace)
    positions, steps = [], []
    backend = SimpleNamespace(trigger=SimpleNamespace(set_world_pose=lambda position: positions.append(position.copy())),
        trigger_used=False, episode=SimpleNamespace(status="submitted"), dt=.004,
        trigger_start=np.array([0., 0., 1.]), trigger_direction=np.array([1., 0., 0.]),
        advance_evaluation=lambda n: steps.append(n), output=tmp_path,
        task_scene=SimpleNamespace(parameters={"order": ["domino_00"]}))
    namespace["trigger_domino"](backend)
    assert len(positions) == sum(steps) == 100
    assert np.max(np.asarray(positions)[:, 0]) == pytest.approx(.03)
    np.testing.assert_allclose(positions[-1], backend.trigger_start)
    assert max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) <= .00060001
    assert json.loads((tmp_path / "trigger.json").read_text())["materials_teleported"] is False
    with pytest.raises(RuntimeError):
        namespace["trigger_domino"](backend)


def test_terminal_contact_read_closes_gzip_and_preserves_points(tmp_path):
    from agentbenchmark.contacts import audit_contacts
    from agentbenchmark.scenes import build
    tree = ast.parse((ROOT / "agentbenchmark/native.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "audit_contacts")
    method.name = "terminal_audit"
    namespace = {"gzip": gzip, "json": json, "audit_contacts": audit_contacts}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "native.audit_contacts", "exec"), namespace)
    recorder = NativeContacts.__new__(NativeContacts)
    recorder.active = {("rod", "ball"): ["rod_00", "ball_00"]}
    recorder.error, recorder.events_seen, recorder.subscription = None, 1, object()
    point = {"separation_m": -1.23456789e-5, "impulse_Ns": [0., .0023456789, 0.],
             "position_world": [.0123456789, -.12, .91], "normal_world": [0., 0., 1.]}
    event = {"event": "persists", "actors": ["rod_00", "ball_00"],
             "colliders": ["/rod/shape_0", "/ball/shape_0"], "actual_contact": True, "points": [point]}
    recorder.events = [event]
    path = tmp_path / "contacts.jsonl.gz"
    recorder.stream = gzip.open(path, "xt", encoding="utf-8", compresslevel=1)
    recorder.record(0)
    recorder.record(1)
    backend = SimpleNamespace(contacts=recorder, output=tmp_path, task_scene=build("rods"), dt=.004)
    trace = SimpleNamespace(frames=[None, None], decision_end=0., trigger_time=None)
    result = namespace["terminal_audit"](backend, trace)
    assert result["coverage_complete"] and result["frames"] == 2 and not result["violations"]
    assert recorder.stream.closed and recorder.subscription is None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert rows[0]["events"] == [event]
    assert rows[0]["pairs"] == rows[1]["pairs"] and rows[1]["events"] == []
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(EOFError):
        namespace["terminal_audit"](backend, trace)
