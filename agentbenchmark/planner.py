"""X5 fixed-mount contact model for the declared table-only planner world.

The root is bolted to the table: that static pair is allowed to touch. Its
collision spheres remain present for self collision; every movable link keeps
the original table collision test. No task-object poses enter this model.
"""
from dataclasses import replace

from curobo._src.cost.cost_scene_collision import SceneCollisionCost
from curobo._src.rollout.cost_manager.cost_manager_robot import RobotCostManager
from env.planner_manager.curobo_planner import CuroboPlanner


class MountedSceneCollisionCost(SceneCollisionCost):
    def __init__(self, config):
        super().__init__(config)
        self.mount_indices = tuple(config.mount_indices)

    def forward(self, state, idxs_env_query=None, trajectory_dt=None):
        spheres = state.robot_spheres.clone()
        # Negative radius disables only these queries, not shared FK/self spheres.
        for index in self.mount_indices:
            spheres[..., index, 3].fill_(-1.)
        return super().forward(replace(state, robot_spheres=spheres), idxs_env_query, trajectory_dt)


class MountedCostManager(RobotCostManager):
    def register_cost(self, name, component):
        if name == "scene_collision":
            mounted = MountedSceneCollisionCost(component.config)
            if not component.enabled:
                mounted.disable_cost()
            component = mounted
        super().register_cost(name, component)


def mounted_world_config(config):
    """Apply one allowed static pair to all optimizer and feasibility rollouts."""
    for rollout in [*config.optimizer_rollout_configs, config.metrics_rollout_config]:
        kin = rollout.transition_model_cfg.robot_config.kinematics.kinematics_config
        indices = kin.get_sphere_index_from_link_name("base_link").cpu().tolist()
        if not indices:
            raise ValueError("Missing X5 fixed-base sphere mapping")
        for name in ("cost_cfg", "constraint_cfg", "hybrid_cost_constraint_cfg"):
            manager = getattr(rollout, name)
            if manager is not None and manager.scene_collision_cfg is not None:
                manager.class_type = MountedCostManager
                manager.scene_collision_cfg.mount_indices = indices
    return config


class MountedX5Planner(CuroboPlanner):
    def _build_robot_and_scene_cfg(self, yml_data, table_height):
        robot, scene = super()._build_robot_and_scene_cfg(yml_data, table_height)
        if abs(table_height) > 1e-8 or robot["robot_cfg"]["kinematics"]["base_link"] != "base_link":
            raise ValueError("Mounted X5 planner requires the calibrated fixed tabletop base")
        return robot, scene

    def _build_ik_cfg(self):
        return mounted_world_config(super()._build_ik_cfg())

    def _build_motion_planner_cfg(self, max_batch_size):
        config = super()._build_motion_planner_cfg(max_batch_size)
        if config.graph_planner_config is not None:
            raise ValueError("Mounted X5 configuration expects the pinned non-graph planner")
        mounted_world_config(config.ik_solver_config)
        mounted_world_config(config.trajopt_solver_config)
        return config
