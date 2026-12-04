# Third-party components

- RoboTower: vendored foundation, original source revision `90f33d681428a82d2cdaf1c1ef76a6c3bf3ab1a2`; see `foundation/RoboTower/LICENSE` and `foundation/RoboTower/THIRD_PARTY_NOTICES.md`.
- RoboDojo: pinned Git submodule, see `foundation/RoboDojo/LICENSE`. Its required IsaacLab and cuRobo submodules retain their own licenses. Source revisions are fixed in `foundation/RoboTower/src/robotower/runtime-lock.json`.
- Scene/robot assets: `RoboDojo-Benchmark/RoboDojo` dataset revision `269457a3b42d8d0ae69898a601f2c1487c2f826e`. The dataset card declares Apache-2.0. The native installer downloads the robot and scene files listed in `configs/assets.json`. The two bundled wood textures are credited in [the visual asset manifest](agentbenchmark/visual_assets/manifest.json).
- NVIDIA Isaac Sim is installed separately under NVIDIA's terms.
