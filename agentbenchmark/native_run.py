"""Child process started by scripts/run_native.py after GPU/runtime preflight."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import traceback


def prepare_native_asset(output, asset):
    """Author USD only after Kit has registered its Python modules."""
    if (output / "launch.json").exists():
        raise FileExistsError("Native launch is already finalized")
    from .export import read_scene, write_scene
    plan_path = output / "launch_plan.json"
    plan = json.loads(plan_path.read_text())
    scene = read_scene(asset.with_suffix(".json"))
    from .initialization import settling_seconds
    plan["pre_policy_settling_s"] = settling_seconds(scene)
    from .dynamic_scenes import NAMES as DYNAMIC_NAMES
    from .household_scenes import NAMES as HOUSEHOLD_NAMES
    if scene.task in HOUSEHOLD_NAMES:
        from .household_assets import write_household_scene
        write_household_scene(scene,asset)
    elif scene.task in DYNAMIC_NAMES:
        from .dynamic_assets import write_dynamic_scene
        write_dynamic_scene(scene,asset)
    else:
        write_scene(scene, asset)
    for name, digest in plan["source_sha256"].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Launch input changed during startup: {name}")
    for path in (asset, plan_path):
        plan["source_sha256"][str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with (output / "launch.json").open("x") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
    return scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not (args.output / "launch_plan.json").is_file():
        parser.error("Use scripts/run_native.py for runtime validation and source capture")
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    args.enable_cameras = True
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    add_zero_delay_kit_args(args)
    app = env = session = video = None
    controller_log = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    try:
        app = AppLauncher(args).app
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        from robotower.config import build_config
        from robotower.recording import VideoRecorder
        scene = prepare_native_asset(args.output, args.asset)
        from .native import AgentBenchmarkEnv
        from .observation import calibration, VERSION
        from .session import Session
        from .dynamic_scenes import NAMES as DYNAMIC_NAMES
        if scene.task in DYNAMIC_NAMES:
            from .dynamic_native import DynamicEnv as AgentBenchmarkEnv
            from .dynamic_session import DynamicSession as Session
        from .household_scenes import NAMES as HOUSEHOLD_NAMES
        if scene.task in HOUSEHOLD_NAMES:
            from .household_native import HouseholdEnv as AgentBenchmarkEnv
        from .challenge_scenes import NAMES as CHALLENGES
        if scene.task in CHALLENGES:
            from .challenge_native import ChallengeEnv as AgentBenchmarkEnv
        controller_log = (args.output / "controller.jsonl").open("x")

        def record(value):
            controller_log.write(json.dumps(value, allow_nan=False) + "\n")
            controller_log.flush()

        env = AgentBenchmarkEnv(build_config(args.seed), app, scene, args.asset, args.output, args.budget, record)
        clock_config = json.loads((args.output / "launch.json").read_text()).get("api_clock")
        if clock_config:
            from .api_clock import ApiClock
            clock = ApiClock(**clock_config)
            if env.dt != .004:
                raise ValueError("API clock requires 4 ms physics steps")
            env.decision_deadline = clock.deadline
            env.api_clock_mode = clock.mode
        env.reset(seed=[args.seed])
        (args.output / "observation_contract.json").write_text(json.dumps({"contract": VERSION,
            "calibration": calibration(scene.task, args.budget), "robot": env.spatial.feedback.provenance,
            "end_to_end_native_acceptance": "pending"}, ensure_ascii=False, indent=2) + "\n")
        if json.loads((args.output / "launch.json").read_text()).get("render_mode", "continuous") == "continuous":
            video = VideoRecorder(env, args.output / "videos")
            env.video = video
        def send_reply(response):
            print(json.dumps(response, ensure_ascii=False, allow_nan=False), file=replies, flush=True)

        session = Session(env, args.output, "native_capture", send_reply)
        if clock_config:
            session.api_clock = clock
        session.start()
        for line in sys.stdin:
            if clock_config and clock_config['mode'] == 'running' and line.startswith('clock-progress '):
                seq, sent, through = map(int, line.split()[1:])
                clock.advance_pending(session, seq, sent, through)
                continue
            session.request(line)
            if env.episode.status != "running":
                break
        if not session.completed:
            raise RuntimeError("Input closed before a terminal decision; episode interrupted")
    except BaseException as exc:
        (args.output / "error.json").write_text(json.dumps({"type": type(exc).__name__,
            "message": str(exc), "traceback": traceback.format_exc()}, indent=2) + "\n")
        raise
    finally:
        # Finalize Python evidence before native teardown. All outputs remain on failure.
        try:
            if session:
                session.close()
        finally:
            try:
                if video:
                    video.close()
                if controller_log:
                    controller_log.close()
            finally:
                try:
                    if env:
                        env.close()
                finally:
                    if app:
                        app.close()
                    replies.close()


if __name__ == "__main__":
    main()
