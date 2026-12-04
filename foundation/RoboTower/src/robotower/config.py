"""Fixed native robot, table and three-camera configuration."""
from pathlib import Path
from omegaconf import OmegaConf
from env.global_configs import ENV_CONFIG_PATH

def build_config(seed=0):
    root = Path(ENV_CONFIG_PATH)
    names = {"sim": "sim_config", "scene": "default", "robot": "dual_x5", "camera": "camera_config"}
    config = OmegaConf.create({key: OmegaConf.load(root / key / f"{name}.yml") for key, name in names.items()})
    config.sim.scene.num_envs = 1
    config.sim.seed = [seed]
    config.camera.default_frequency = 25
    # Remove the decorative camera stand; camera/robot mounts still work.
    config.scene.pop("Geometry", None)
    from robotower.calibration import TABLE
    config.robot.planner_tabletop_z = TABLE["top_z_m"]
    config.task_env = {}
    return config
