"""Manufactured evidence exercises the auditor, never native task acceptance."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from dataclasses import asdict, replace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from agentbenchmark.export import write_scene
from agentbenchmark.run_audit import audit
from agentbenchmark.session import Session
from agentbenchmark.initialization import screen, settling_seconds
from agentbenchmark.evaluation import load_trace
from test_session import PhysicsFixture, ROOT


def write(path, data):
    path.write_text(json.dumps(data))


def make_evidence(root):
    backend = PhysicsFixture("rods", 1)
    backend.dt = .004
    session = Session(backend, root, "synthetic_fixture", lambda reply: None)
    session.start()
    session.request('{"op":"submit","reason":"manufactured audit fixture"}')
    session.close()
    write_scene(backend.task_scene, root / "input/task.usda")
    first = load_trace(root / "trace.json").frames[0]
    settling = [replace(first, t=i * backend.dt)
                for i in range(round(settling_seconds(backend.task_scene) / backend.dt) + 1)]
    (root / "initialization_frames.jsonl").write_text("".join(json.dumps(asdict(f)) + "\n" for f in settling))
    write(root / "initialization.json", {"native_physics_started": True,
        "screen": screen(backend.task_scene, settling, backend.dt),
        "initial": asdict(settling[0]),
        "materials": {b.name: {"mass": True, "com": True, "inertia": True}
                      for b in backend.task_scene.bodies if not b.static}})
    hashes = {}
    for relative in ("agentbenchmark/native.py", "agentbenchmark/session.py", "agentbenchmark/run_audit.py"):
        target = root / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    target = root / "source/robotower/control.py"
    target.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "foundation/RoboTower/src/robotower/control.py", target)
    for directory in (root / "source", root / "input"):
        for path in directory.rglob("*"):
            if path.is_file():
                hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    launch = {"preflight": {"passed": True}, "foundation": {"passed": True},
        "pre_policy_settling_s": settling_seconds(backend.task_scene),
        "gpu_binding": {"cuda_visibility_preserved": True, "render_max_gpu_count": 1, "cuda_device": "cuda:0"},
        "source_sha256": hashes, "physics_dt": .004}
    write(root / "launch_plan.json", launch)
    hashes["launch_plan.json"] = hashlib.sha256((root / "launch_plan.json").read_bytes()).hexdigest()
    write(root / "launch.json", launch)
    # Preserve synthetic labels: a complete file set still must fail native provenance.
    with gzip.open(root / "contacts.jsonl.gz", "xt", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in backend.contacts)
    for name in ("sensor_audit.jsonl", "robot_audit.jsonl"):
        (root / name).write_text('{"passed":true}\n' * 2)
    videos = root / "videos"
    videos.mkdir()
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)
    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        Image.fromarray(pixels).save(root / (name + ".png"))
        writer = imageio_ffmpeg.write_frames(str(videos / (name + ".mp4")), (640, 480), fps=25,
                                             codec="libx264", pix_fmt_out="yuv420p")
        writer.send(None)
        for _ in range(76):
            writer.send(pixels)
        writer.close()
    write(videos / "recording.json", {"frames": 76, "physics_steps": 750, "fps": 25,
        "videos": [name + ".mp4" for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")]})


def test_audit_decodes_videos_but_rejects_synthetic_as_native(tmp_path):
    make_evidence(tmp_path)
    report = audit(tmp_path)
    assert not report["passed"] and not report["native_task_accepted"]
    failures = [row["check"] for row in report["checks"] if not row["passed"]]
    assert failures == ["native_trace"], report
    assert len([row for row in report["checks"] if row["check"].startswith("decode_") and row["passed"]]) == 3
    # The same evidence must reject tampering and an incomplete video.
    (tmp_path / "source/agentbenchmark/native.py").write_text("tampered")
    launch = json.loads((tmp_path / "launch.json").read_text())
    launch["pre_policy_settling_s"] += 1.
    write(tmp_path / "launch.json", launch)
    (tmp_path / "videos/cam_head.mp4").write_bytes(b"truncated")
    report = audit(tmp_path)
    checks = {row["check"]: row["passed"] for row in report["checks"]}
    assert not checks["source_and_assets"] and not checks["decode_cam_head.mp4"]
    assert not checks["initial_scene_screen"]
    initial = json.loads((tmp_path / "initialization.json").read_text())
    initial["initial"]["poses"]["rod_00"][0] += .01
    write(tmp_path / "initialization.json", initial)
    checks = {row["check"]: row["passed"] for row in audit(tmp_path)["checks"]}
    assert not checks["initial_to_decision_continuity"]


def test_missing_native_evidence_is_not_a_pass(tmp_path):
    report = audit(tmp_path)
    assert not report["passed"] and not report["native_task_accepted"]


def test_relocated_evidence_keeps_images_inside_explicit_original_root(tmp_path):
    original = tmp_path / 'original'
    original.mkdir()
    make_evidence(original)
    # Use absolute capture paths, as the native backend does.
    events = original / 'events.jsonl'
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    for row in rows:
        if row['event'] == 'wire_reply':
            row['payload']['images'] = {k: str(original / Path(v).name)
                                        for k, v in row['payload']['images'].items()}
    events.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    relocated = tmp_path / 'relocated'
    original.rename(relocated)
    failures = [r['check'] for r in audit(relocated, original)['checks'] if not r['passed']]
    assert failures == ['native_trace']
    # An unrelated absolute path is never rebased by basename.
    for row in rows:
        if row['event'] == 'wire_reply':
            row['payload']['images']['cam_head'] = '/unrelated/cam_head.png'
            break
    (relocated / 'events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result = audit(relocated, original)
    assert any(r['check'] == 'evidence_complete' and not r['passed'] for r in result['checks'])


def test_on_demand_requires_observations_and_matching_launch_plan(tmp_path):
    make_evidence(tmp_path)
    launch = json.loads((tmp_path / 'launch.json').read_text())
    launch['render_mode'] = 'on_demand'
    write(tmp_path / 'launch.json', launch)
    checks = {c['check']: c['passed'] for c in audit(tmp_path)['checks']}
    assert not checks['render_mode'] and not checks['observation_only_capture']
    plan = json.loads((tmp_path / 'launch_plan.json').read_text())
    write(tmp_path / 'launch_plan.json', {**plan, 'render_mode': 'on_demand'})
    launch['source_sha256']['launch_plan.json'] = hashlib.sha256((tmp_path / 'launch_plan.json').read_bytes()).hexdigest()
    write(tmp_path / 'launch.json', launch)
    (tmp_path / 'videos').rename(tmp_path / 'fixture_videos')
    failures = [c['check'] for c in audit(tmp_path)['checks'] if not c['passed']]
    assert failures == ['native_trace']
    (tmp_path / 'cam_head.png').write_bytes(b'truncated')
    assert any(c['check'] == 'evidence_complete' and not c['passed'] for c in audit(tmp_path)['checks'])
