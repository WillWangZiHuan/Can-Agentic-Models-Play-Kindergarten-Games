# RoboTower foundation

RoboLudus uses this Python package for robot commands, motion planning, observations, recording and runtime validation. Install from the RoboLudus root with:

```bash
python -m pip install -e './foundation/RoboTower[test]'
python -m pytest -q foundation/RoboTower/tests
```

See the root `README.md` for complete native installation and all twenty tasks. The source lock is `src/robotower/runtime-lock.json`; third-party notices and the original license are retained alongside this file.
