#!/usr/bin/env bash
# Run inside a dedicated Python 3.11 environment, on Linux x86_64 with CUDA 12.8.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime="$project_root/foundation/RoboDojo"
python - <<'PY'
import platform, sys
from pathlib import Path
assert platform.system() == 'Linux' and platform.machine() == 'x86_64' and sys.version_info[:2] == (3, 11), 'Linux x86_64 / Python 3.11 required'
assert sys.prefix != sys.base_prefix or (Path(sys.prefix)/'conda-meta').is_dir(), 'Activate a dedicated virtualenv or Conda environment first'
PY
for program in git nvidia-smi vulkaninfo nvcc cmake; do command -v "$program" >/dev/null; done
git -C "$project_root" submodule update --init -- foundation/RoboDojo
git -C "$runtime" submodule update --init -- third_party/IsaacLab third_party/curobo
export PYTHONNOUSERSITE=1
export PIP_USER=0
python -m pip install --upgrade pip
python -m pip install 'setuptools<82' 'setuptools_scm>=6.2' wheel
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'isaacsim[all,extscache]==5.1.0.0' --extra-index-url https://pypi.nvidia.com
python -m pip install -r "$project_root/configs/native-constraints.txt"
python "$project_root/scripts/configure_native_sources.py"
python -m pip install -e "$runtime/third_party/curobo[cu12]" --no-build-isolation -c "$project_root/configs/native-constraints.txt"
python -m pip install -e "$project_root/foundation/RoboTower" -e "$project_root[native]" -c "$project_root/configs/native-constraints.txt"
python "$project_root/scripts/download_assets.py"
python "$project_root/scripts/verify_foundation.py"
python -m pip check
PYTHONPATH="$runtime/third_party/curobo${PYTHONPATH:+:$PYTHONPATH}" python -m robotower.cli doctor --robodojo-root "$runtime"
