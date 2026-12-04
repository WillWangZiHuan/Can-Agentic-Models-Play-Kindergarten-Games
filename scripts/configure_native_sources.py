"""Expose pinned Isaac Lab sources in this dedicated virtual environment."""
import json
from pathlib import Path
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.prefix == sys.base_prefix and not (Path(sys.prefix)/'conda-meta').is_dir():
        raise RuntimeError('Use a dedicated virtualenv or Conda environment')
    lock = json.loads((ROOT/'foundation/RoboTower/src/robotower/runtime-lock.json').read_text())
    paths = [ROOT/'foundation/RoboDojo'/entry['path'] for entry in lock['native_source_packages'].values()]
    if not all(path.is_dir() for path in paths):
        raise FileNotFoundError('Initialize the pinned IsaacLab submodule first')
    target = Path(sysconfig.get_path('purelib'))/'00_agentbenchmark_native_sources.pth'
    target.write_text(''.join(str(path.resolve())+'\n' for path in paths))
    print(target)


if __name__ == '__main__':
    main()
