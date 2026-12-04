"""USD module registration and immutable launch-input regression checks."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from agentbenchmark.native_run import prepare_native_asset
from agentbenchmark.scenes import build

ROOT = Path(__file__).resolve().parents[1]


def test_parent_launch_does_not_require_kit_usd_modules(tmp_path, monkeypatch):
    from robotower import cli, gpu_binding
    spec = importlib.util.spec_from_file_location("native_entry", ROOT / "scripts/run_native.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setitem(sys.modules, "pxr", None)
    monkeypatch.setattr(cli, "inspect_runtime", lambda root: {"passed": True})
    monkeypatch.setattr(gpu_binding, "allocated_renderer", lambda: {"vulkan_renderer_ordinal": 0})
    output = tmp_path / "episode"

    def run(command, **kwargs):
        if command[1].endswith("verify_foundation.py"):
            return SimpleNamespace(returncode=0, stdout='{"passed":true}', stderr="")
        assert command[3] == "agentbenchmark.native_run"
        assert (output / "input/task.json").is_file()
        assert (output / "launch_plan.json").is_file()
        assert not (output / "input/task.usda").exists()
        assert not (output / "launch.json").exists()
        return SimpleNamespace(returncode=29)

    monkeypatch.setattr(entry.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["run_native.py", "--task", "tower", "--budget", "2",
                                     "--output", str(output), "--execute", "--headless"])
    assert entry.main() == 29  # A failed child cannot be reported as a completed run.


@pytest.mark.parametrize("task", ["tower", "jenga", "cantilever", "rods", "rocker", "domino"])
def test_native_asset_finalization_preserves_frozen_scene(task, tmp_path):
    scene = build(task)
    asset = tmp_path / "input/task.usda"
    asset.parent.mkdir()
    metadata = asset.with_suffix(".json")
    metadata.write_text(json.dumps(scene.to_dict(), ensure_ascii=False, indent=2) + "\n")
    plan = {"source_sha256": {"input/task.json": hashlib.sha256(metadata.read_bytes()).hexdigest()}}
    plan_path = tmp_path / "launch_plan.json"
    plan_path.write_text(json.dumps(plan))
    original_plan = plan_path.read_bytes()
    loaded = prepare_native_asset(tmp_path, asset)
    assert loaded.task == task and asset.is_file()
    assert plan_path.read_bytes() == original_plan
    launch = json.loads((tmp_path / "launch.json").read_text())
    assert launch["pre_policy_settling_s"] == (60. if task == "rods" else 3.)
    assert set(launch["source_sha256"]) == {"input/task.json", "input/task.usda", "launch_plan.json"}
    assert all(hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
               for name, digest in launch["source_sha256"].items())
    with pytest.raises(FileExistsError):
        prepare_native_asset(tmp_path, asset)
