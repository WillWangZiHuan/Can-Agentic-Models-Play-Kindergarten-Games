"""Inspect completed native public replies using that run's captured validator."""
import argparse
from copy import deepcopy
import hashlib
import json
from importlib import import_module
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.run.resolve()
    sys.path.insert(0, str(root / "source"))
    package = "agentbenchmark"
    captured = import_module(f"{package}.observation")
    validate, model_text = captured.validate, captured.model_text
    if not Path(captured.__file__).resolve().is_relative_to(root / "source"):
        raise RuntimeError("Validator must come from this run's captured source")

    def read(name):
        return json.loads((root / name).read_text())

    def rows(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]

    episode, audit, launch = read("episode.json"), read("run_audit.json"), read("launch.json")
    replies = [row["payload"] for row in rows("events.jsonl") if row["event"] == "wire_reply"]
    task = replies[0]["calibration"]["task"]["task"]
    parameters = read("input/task.json")["parameters"] if task == "curling" else {}
    mode_arg = {"curling_mode": parameters["stroke_mode"]} if "stroke_mode" in parameters else {}
    budget = episode["budget"]
    checks = {"completed_native_recording": audit["passed"] and episode["recording_completed"],
              "all_interactions_recorded": len(replies) == episode["used"] + 1}
    checks["captured_source_and_asset_hashes"] = all(
        (root / name).resolve().is_relative_to(root)
        and hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
        for name, digest in launch["source_sha256"].items())
    rejected, accepted = {}, []
    probes = [((), "object_poses", {}), ((), "contacts", []), ((), "score", 1),
              ((), "depth", []), ((), "segmentation", []),
              (("state",), "object_poses", {}), (("state",), "score", 1),
              (("control_template",), "object_targets", {}),
              (("calibration", "task"), "hidden_physics", {}),
              (("feedback",), "error", "private object pose: [0,0,0]")]
    for index, reply in enumerate(replies):
        validate(reply, task, budget, **mode_arg)
        text = json.loads(model_text(reply, task, budget, **mode_arg))
        if text != {k: v for k, v in reply.items() if k != "images"}:
            raise ValueError("Model text changed the validated public envelope")
        for path, key, value in probes:
            candidate = deepcopy(reply)
            target = candidate
            for name in path:
                if name == "feedback" and name not in target:
                    target[name] = {"executed": False}
                target = target[name]
            target[key] = value
            label = ".".join((*path, key))
            try:
                validate(candidate, task, budget, **mode_arg)
            except ValueError:
                rejected[label] = rejected.get(label, 0) + 1
            else:
                accepted.append({"reply": index, "probe": label})
    checks["strict_public_replies_and_model_text"] = True
    checks["truth_injection_rejected"] = not accepted and sum(rejected.values()) == len(replies) * len(probes)
    robot, sensor = rows("robot_audit.jsonl"), rows("sensor_audit.jsonl")
    checks["every_reply_robot_and_sensor_audited"] = len(robot) == len(sensor) == len(replies) and all(
        row["passed"] for row in robot + sensor)
    checks["planner_table_only_at_every_observation"] = all(
        arm["planner_table_only"] and set(arm["planner_scene"]) == {"cuboid"}
        and set(arm["planner_scene"]["cuboid"]) == {"table"}
        for row in robot for arm in row["arms"].values())
    sources = ["launch.json", "events.jsonl", "episode.json", "run_audit.json", "robot_audit.jsonl", "sensor_audit.jsonl",
               f"source/{package}/observation.py", f"source/{package}/protocol.py",
               f"source/{package}/native.py", f"source/{package}/session.py"]
    result = {"run": str(root), "task": task, "passed": all(checks.values()), "checks": checks,
              "auditor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "public_reply_count": len(replies), "mutation_rejections": rejected,
              "unexpectedly_accepted_mutations": accepted,
              "recorded_feedback": [r["feedback"] for r in replies if "feedback" in r],
              "evidence_sha256": {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in sources},
              "scope": "recorded native public replies, per-observation planner maps, and rejection probes on copies",
              "not_proven": ["autonomous model client history isolation", "unrecorded future executions",
                             "physical gameplay success", "native execution of injected invalid requests"]}
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps({"task": task, "passed": result["passed"], "replies": len(replies),
                      "rejected_probes": sum(rejected.values())}))
    if not result["passed"]:
        raise RuntimeError("Native information audit failed")


if __name__ == "__main__":
    main()
