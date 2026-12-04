"""Check the copied source and asset bytes without starting native physics."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def main():
    failures = []
    checked = 0
    manifests = ["configs/foundation-lock.json", "configs/assets.json"]
    for name in manifests:
        data = json.loads((ROOT / name).read_text())
        for entry in data["files"]:
            path = ROOT / entry["path"]
            checked += 1
            if not path.resolve().is_relative_to(ROOT) or not path.is_file():
                failures.append({"path": entry["path"], "error": "missing or external file"})
                continue
            content = path.read_bytes()
            if len(content) != entry["size"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
                failures.append({"path": entry["path"], "error": "size or SHA-256 mismatch"})

    sources = json.loads((ROOT / manifests[0]).read_text())
    for repo in sources["repositories"]:
        path = ROOT / repo["destination"]
        if repo["method"].startswith("independent local git clone"):
            result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                                    capture_output=True, text=True)
            if result.returncode or result.stdout.strip() != repo["commit"]:
                failures.append({"path": repo["destination"], "error": "revision mismatch"})

    runtime = ROOT / "foundation/RoboDojo"
    robot = runtime / "Assets/Robots/x5"
    expected = (robot / "curobo_tmp.yml").read_text().replace("${ASSETS_PATH}", str(runtime))
    expected = expected.replace("$ASSETS_PATH", str(runtime))
    generated = robot / "curobo.yml"
    if not generated.is_file() or generated.read_text() != expected:
        failures.append({"path": str(generated.relative_to(ROOT)),
                         "error": "regenerate curobo.yml using utils/update_embodiment_config_path.py"})

    meshes = 0
    for node in ET.parse(robot / "X5A.urdf").getroot().iter("mesh"):
        name = node.get("filename")
        target = (robot / name).resolve()
        meshes += 1
        if not target.is_relative_to(runtime / "Assets") or not target.is_file():
            failures.append({"path": name, "error": "unresolved or external URDF mesh"})

    report = {"passed": not failures, "checked_files": checked,
              "urdf_mesh_references": meshes, "failures": failures,
              "native_physics_started": False,
              "scope": "source/asset integrity, pinned revisions, local planner paths and URDF meshes"}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
