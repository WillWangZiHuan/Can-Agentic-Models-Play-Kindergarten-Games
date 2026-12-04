"""Plan a new AgentBenchmark run; --execute requires the pinned native GPU runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "foundation/RoboTower/src")]


def main():
    from agentbenchmark.dynamic_registry import NAMES, build
    from agentbenchmark.protocol import public_task
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(NAMES), required=True)
    parser.add_argument("--budget", type=int, choices=range(1, 101), default=100)
    parser.add_argument("--seed", type=int, help="Replay this layout; omitted seeds are drawn per episode")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--headless", action="store_true")
    from agentbenchmark.api_clock import MODES
    parser.add_argument("--api-clock", choices=MODES)
    parser.add_argument("--deadline-steps", type=int)
    parser.add_argument("--render-mode", choices=("continuous", "on_demand"), default="continuous")
    parser.add_argument("--frozen-scene", type=Path)
    parser.add_argument("--layout-sha256")
    args = parser.parse_args()
    if ((args.api_clock == "running" and args.deadline_steps is None) or
            (args.deadline_steps is not None and (args.api_clock is None or args.deadline_steps <= 0))):
        parser.error("A positive --deadline-steps is required for a running API clock")
    if args.execute and args.output is None:
        parser.error("--output is required with --execute")
    if args.seed is not None and args.seed<0:
        parser.error("--seed must be nonnegative")
    if (args.frozen_scene is None) != (args.layout_sha256 is None) or (args.frozen_scene and args.seed is None):
        parser.error("A frozen scene requires its authored layout SHA-256 and explicit seed")
    if args.frozen_scene:
        from scripts.check_seeded_layouts import authored_layout_digest
        scene_data = json.loads(args.frozen_scene.read_text())
        if (scene_data['task'] != args.task or scene_data['parameters']['seed'] != args.seed or
                authored_layout_digest(scene_data).hex() != args.layout_sha256):
            parser.error("Frozen scene does not match the declared task, seed, and layout digest")
    plan = {"task": args.task, "seed": args.seed,
            "public_task": public_task(args.task, args.budget), "native_task_accepted": False,
            "native_physics_started": False, "mode": "robot_stdio", "render_mode": args.render_mode}
    if args.api_clock:
        plan["api_clock"] = {"mode": args.api_clock, "deadline_steps": args.deadline_steps}
    if args.frozen_scene:
        plan["layout_sha256"] = args.layout_sha256
    if not args.execute:
        if args.seed is None:plan["seed"]=secrets.randbelow(2**31)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    output = args.output.resolve()
    if output.exists():
        parser.error("Output already exists; use a new episode directory")
    runtime = ROOT / "foundation/RoboDojo"
    # Prefer the project's pinned cuRobo source without installing into the old environment.
    sys.path.insert(0, str(runtime / "third_party/curobo"))
    from robotower.cli import inspect_runtime, runtime_lock
    preflight = inspect_runtime(runtime)
    if not preflight["passed"]:
        print(json.dumps(preflight, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    integrity = subprocess.run([sys.executable, str(ROOT / "scripts/verify_foundation.py")],
                               text=True, capture_output=True, check=False)
    if integrity.returncode:
        print(integrity.stdout + integrity.stderr, file=sys.stderr)
        return 2
    from robotower.gpu_binding import allocated_renderer
    binding = allocated_renderer()
    output.mkdir(parents=True, exist_ok=False)
    if args.seed is None:
        from agentbenchmark.episode_seed import automatic_seed
        args.seed=automatic_seed(args.task,output.parent)
        plan["seed"]=args.seed
    if not args.frozen_scene:
        scene_data = build(args.task, args.seed).to_dict()
    source = output / "source"
    source.mkdir()
    for name, origin in (("agentbenchmark", ROOT / "agentbenchmark"), ("robotower", ROOT / "foundation/RoboTower/src/robotower")):
        shutil.copytree(origin, source / name, ignore=shutil.ignore_patterns("__pycache__"))
    asset = output / "input/task.usda"
    asset.parent.mkdir()
    asset.with_suffix(".json").write_text(json.dumps(scene_data, ensure_ascii=False, indent=2) + "\n")
    hashes = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
              for directory in (source, output / "input") for p in sorted(directory.rglob("*")) if p.is_file()}
    (output / "launch_plan.json").write_text(json.dumps({**plan, "runtime": str(runtime), "runtime_lock": runtime_lock(),
        "preflight": preflight, "foundation": json.loads(integrity.stdout), "gpu_binding": binding,
        "source_sha256": hashes, "physics_dt": .004}, ensure_ascii=False, indent=2) + "\n")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", min(8, os.cpu_count() or 1)))
    kit = (f'--/renderer/activeGpu={binding["vulkan_renderer_ordinal"]} '
           '--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false '
           '--/renderer/multiGpu/maxGpuCount=1 --/crashreporter/enabled=false '
           f'--/plugins/carb.tasking.plugin/threadCount={cpus} '
           f'--/plugins/omni.tbb.globalcontrol/maxThreadCount={cpus}')
    command = [sys.executable, "-u", "-m", "agentbenchmark.native_run", "--asset", str(asset),
               "--output", str(output), "--budget", str(args.budget), "--seed", str(args.seed),
               "--device", "cuda:0", "--kit_args", kit]
    if args.headless:
        command.append("--headless")
    environment = dict(os.environ)
    pinned_sources=[str(runtime/entry['path']) for entry in runtime_lock()['native_source_packages'].values()]
    environment["PYTHONPATH"] = os.pathsep.join([str(source), str(runtime), str(runtime / "third_party/curobo"),*pinned_sources])
    result = subprocess.run(command, cwd=source, env=environment, check=False, close_fds=False)
    if result.returncode:
        return result.returncode
    episode = json.loads((output / "episode.json").read_text())
    if (not episode["recording_completed"] or episode["unconfirmed_request"]
            or episode["status"] not in ("submitted", "budget_exhausted")
            or (output / "error.json").exists() or not (output / "score.json").is_file()):
        raise RuntimeError("Native run did not complete; retained evidence requires inspection")
    # Audit with this run's captured source, so workspace edits during a long
    # episode cannot change its recording format or verification semantics.
    subprocess.run([sys.executable, "-m", "agentbenchmark.run_audit", str(output)],
                   cwd=source, env=environment, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
