"""Bending of yielded paper creases using equal and opposite spatial torques."""
import numpy as np
from scipy.spatial.transform import Rotation


def twist_and_gradient(rotations, parents, children, axes):
    """Return the relative axial angle and its spatial derivative in world coordinates."""
    parent = rotations[parents]
    relative = (parent.inv() * rotations[children]).as_quat()
    vector = relative[:, :3]
    scalar = relative[:, 3]
    axial = np.einsum('ij,ij->i', vector, axes)
    denominator = scalar**2 + axial**2
    defined = denominator > 1e-10
    gradient = np.zeros_like(vector)
    # A pure transverse half turn has no unique twist about the edge.
    w = scalar[defined, None]
    v = vector[defined]
    axis = axes[defined]
    gradient[defined] = (
        w**2 * axis + w * np.cross(v, axis) + axial[defined, None] * v
    ) / denominator[defined, None]
    return 2 * np.arctan2(axial, scalar), parent.apply(gradient)


class YieldedPaperBending:
    """Step the axial spring and damper of yielded creases before the PhysX contact solve."""

    def __init__(self, scene, folds, stage, root, dt):
        import omni.physics.tensors as tensors
        from pxr import UsdUtils

        self.folds = folds
        self.material = folds.material
        self.dt = dt
        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        self.simulation = tensors.create_simulation_view('numpy', stage_id)
        self.simulation.set_subspace_roots('/')
        self.bodies = self.simulation.create_rigid_body_view(root + '/*')
        body_ids = {path: index for index, path in enumerate(self.bodies.prim_paths)}
        self.ids = np.array([body_ids[root + '/' + name] for name in self.material.names], dtype=np.int32)
        mapping = scene.mapping()
        self.inverse_inertias = np.array([
            np.linalg.inv(mapping[name].mass_properties()[2]) for name in self.material.names
        ])
        self.damping = float(scene.parameters['passive_damping_Nms_per_rad'])
        self.previous = None
        self.torques = np.zeros((self.bodies.count, 3), dtype=np.float32)
        self.steps = 0
        self.loaded_steps = 0
        self.maximum_net_torque = 0.

    def step(self):
        dt = self.dt
        rotation = Rotation.from_quat(self.bodies.get_transforms()[self.ids, 3:])
        previous, self.previous = self.previous, rotation
        self.steps += 1
        if not self.folds.damaged:
            return

        if previous is None:
            # Before the first integration these are the authored initial velocities.
            omega = self.bodies.get_velocities()[self.ids, 3:].astype(float)
        else:
            omega = (rotation * previous.inv()).as_rotvec() / dt

        material = self.material
        selected = np.array(sorted(self.folds.discrete_hinges))
        parents = material.parents[selected]
        children = material.children[selected]
        angle, gradient = twist_and_gradient(rotation, parents, children, material.axes[selected])
        strain = (angle - np.deg2rad(material.rest[selected]) + np.pi) % (2 * np.pi) - np.pi
        count = len(selected)
        jacobian = np.zeros((count, len(self.ids), 3))
        rows = np.arange(count)
        jacobian[rows, parents] = -gradient
        jacobian[rows, children] = gradient

        basis = rotation.as_matrix()
        inverse = basis @ self.inverse_inertias @ np.swapaxes(basis, 1, 2)
        flat = jacobian.reshape(count, -1)
        inverse_effective_inertia = np.einsum('ibd,bde->ibe', jacobian, inverse).reshape(count, -1) @ flat.T
        rate = np.einsum('ibd,bd->i', jacobian, omega)
        stiffness = material.stiffness[selected]
        # Backward Euler for all coupled moments, before contacts and other joint constraints.
        damping_sum = self.damping + dt * stiffness
        matrix = np.eye(count) + dt * damping_sum[:, None] * inverse_effective_inertia
        moment = np.linalg.solve(matrix, -stiffness * strain - damping_sum * rate)
        body_torque = (flat.T @ moment).reshape(len(self.ids), 3)
        self.torques[self.ids] = body_torque
        self.bodies.apply_forces_and_torques_at_position(
            force_data=None, torque_data=self.torques, position_data=None, indices=self.ids, is_global=True
        )
        self.loaded_steps += 1
        self.maximum_net_torque = max(self.maximum_net_torque, float(np.linalg.norm(body_torque.sum(axis=0))))

    def receipt(self):
        return dict(steps=self.steps, yielded_steps=self.loaded_steps, maximum_net_torque_Nm=self.maximum_net_torque)
