"""Audit finished native run evidence. Passing is not gameplay acceptance."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from dataclasses import asdict

from .dynamic_scenes import NAMES as DYNAMIC_NAMES
from .evaluation import Frame, evaluate, load_trace
from .export import read_scene
from .observation import validate
from .curling_rules import PER_PUCK_VERSION
from .protocol import public_task
from .initialization import screen


def local_file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Run references a missing or external evidence file")
    return path


def audit(directory, original_root=None):
    root = Path(directory).resolve()
    checks = []
    def check(name, passed):
        checks.append({"check": name, "passed": bool(passed)})
    def read(name):
        return json.loads(local_file(root, name).read_text())
    def rows(name):
        with local_file(root, name).open() as stream:
            return [json.loads(line) for line in stream]

    try:
        launch, episode, initial = read("launch.json"), read("episode.json"), read("initialization.json")
        check("runtime_preflight", launch["preflight"]["passed"] and launch["foundation"]["passed"])
        binding = launch["gpu_binding"]
        check("one_allocated_gpu", binding["cuda_visibility_preserved"] is True
              and binding["render_max_gpu_count"] == 1 and binding["cuda_device"] == "cuda:0")
        check("native_started", initial["native_physics_started"])
        check("terminal_episode", episode["recording_completed"] and not episode["unconfirmed_request"]
              and episode["status"] in ("submitted", "budget_exhausted")
              and not (root / "pending_request.json").exists() and not (root / "error.json").exists())
        package = "agentbenchmark"
        required_sources = {"launch_plan.json", "input/task.usda", "input/task.json", f"source/{package}/native.py",
                            f"source/{package}/session.py", f"source/{package}/run_audit.py", "source/robotower/control.py"}
        check("source_and_assets", required_sources <= launch["source_sha256"].keys()
              and all(hashlib.sha256(local_file(root, name).read_bytes()).hexdigest() == digest
                                       for name, digest in launch["source_sha256"].items()))
        check("material_readback", bool(initial["materials"]) and all(all(v.values()) for v in initial["materials"].values()))
        scene = read_scene(local_file(root, "input/task.json"))
        check("material_coverage", set(initial["materials"]) == {b.name for b in scene.bodies if not b.static})
        initial_frames = [Frame(**row) for row in rows("initialization_frames.jsonl")]
        initial_screen = screen(scene, initial_frames, launch["physics_dt"])
        measured = initial_screen["settling_seconds"]
        check("initial_scene_screen", initial_screen == initial["screen"] and initial_screen["passed"]
              and abs(measured - launch.get("pre_policy_settling_s", measured)) < 1e-7)
        trace = load_trace(local_file(root, "trace.json"))
        trace.validate(scene)
        last_setup = asdict(initial_frames[-1])
        last_setup["t"] = 0.
        check("initial_to_decision_continuity", last_setup == initial["initial"] == asdict(trace.frames[0]))
        manifest = read("trace_manifest.json")
        check("native_trace", trace.source == "native_capture" and manifest["source"] == "native_capture"
              and len(trace.frames) == manifest["frames"] and trace.dt == launch["physics_dt"])
        check("trace_hash", hashlib.sha256(local_file(root, "trace.json").read_bytes()).hexdigest() == manifest["trace_sha256"])
        check("physics_stream_matches_export", rows("physics_frames.jsonl") == read("trace.json")["frames"])
        from .contacts import replay_contacts
        clock=local_file(root,'apparatus_clock.json') if scene.task in DYNAMIC_NAMES else None
        contacts=replay_contacts(scene,trace,local_file(root,'contacts.jsonl.gz'),clock)
        score = read("score.json")
        expected = evaluate(scene, trace, contacts, curling_per_puck='eligible_pucks' in score)
        check("score_recomputed", all(score.get(k) == v for k, v in expected.items())
              and score["contact_audit"] == {k:v for k,v in contacts.items() if k!="unheld_tool_pucks" or "eligible_pucks" in score} and score["termination"] == episode["status"])
        check("gameplay_not_overclaimed", score["native_task_accepted"] is False)
        journal = rows("events.jsonl")
        if "api_clock" in launch:
            from .api_clock import verify_events
            clock_events = [row for row in journal if row["event"] == "api_clock"]
            check("api_clock_recomputed", verify_events(launch["api_clock"], clock_events,
                  manifest["decision_tick"], episode["status"]))
        replies = [row["payload"] for row in journal if row["event"] == "wire_reply"]
        check("reply_count", len(replies) == episode["used"] + 1)
        from PIL import Image
        render_mode = launch.get("render_mode", "continuous")
        check("render_mode", render_mode in ("continuous", "on_demand")
              and render_mode == read("launch_plan.json").get("render_mode", "continuous"))
        mode = scene.parameters.get('stroke_mode')
        public_version = None
        if scene.task == 'curling':
            public_version = launch['public_task'].get('score_version', PER_PUCK_VERSION)
            check('curling_public_rules', launch['public_task'] == public_task(
                scene.task, episode['budget'], curling_mode=mode, curling_score_version=public_version))
        for i, reply in enumerate(replies):
            validate(reply, scene.task, episode["budget"], curling_mode=mode, curling_score_version=public_version)
            if reply["state"]["interactions"] != i:
                raise ValueError("Reply interaction index mismatch")
            for name in reply["images"].values():
                # Archived observations retain the original capture directory.
                # Relocation is explicit and must preserve the complete relative path.
                image_path = Path(name)
                if original_root is not None and image_path.is_absolute():
                    image_path = image_path.relative_to(Path(original_root))
                with Image.open(local_file(root, image_path)) as image:
                    image.load()
                    if image.size != (640, 480) or image.mode != "RGB":
                        raise ValueError("Camera output is not the declared RGB image")
        check("public_replies_and_images", True)
        for name in ("sensor_audit.jsonl", "robot_audit.jsonl"):
            records = rows(name)
            check(name, len(records) == len(replies) and all(row["passed"] for row in records))
        if render_mode == "on_demand":
            check("observation_only_capture", not (root / "videos").exists() and bool(replies))
        else:
            recording = read("videos/recording.json")
            check("video_clock", recording["frames"] == (len(trace.frames) - 1) // 10 + 1
                  and recording["physics_steps"] == len(trace.frames) - 1
                  and recording["fps"] == 1 / (10 * trace.dt))
            from robotower.observation_base import CAMERAS
            import imageio_ffmpeg
            check("three_videos", set(recording["videos"]) == {name + ".mp4" for name in CAMERAS})
            for name in recording["videos"]:
                video = local_file(root, "videos/" + name)
                result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video),
                                         "-progress", "pipe:1", "-f", "null", "-"],
                                        capture_output=True, text=True, timeout=120, check=False)
                counts = [int(line.split("=", 1)[1]) for line in result.stdout.splitlines() if line.startswith("frame=")]
                check("decode_" + name, result.returncode == 0 and not result.stderr.strip()
                      and bool(counts) and counts[-1] == recording["frames"])
    except Exception as exc:
        checks.append({"check": "evidence_complete", "passed": False, "error": type(exc).__name__, "detail": str(exc)})
    return {"passed": bool(checks) and all(row["passed"] for row in checks), "checks": checks,
            "scope": "native recording and interface integrity; not physical task or model acceptance",
            "native_task_accepted": False}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--original-root", type=Path, help="original episode directory for relocated evidence")
    args = parser.parse_args()
    result = audit(args.directory, args.original_root)
    with (args.directory / "run_audit.json").open("x") as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
    raise SystemExit(0 if result["passed"] else 1)
