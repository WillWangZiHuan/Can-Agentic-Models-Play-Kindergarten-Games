"""Compare public FK calibration with the active native camera transform store."""
import json
import numpy as np
from transforms3d.quaternions import quat2mat


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    return np.asarray(value)


def _fabric_world_transform(prim_path):
    import usdrt
    from isaacsim.core.utils.prims import get_prim_at_path
    prim = get_prim_at_path(prim_path, fabric=True)
    attr = usdrt.Rt.Xformable(prim).GetFabricHierarchyWorldMatrixAttr()
    if not attr.IsValid():
        raise ValueError('Rendered camera has no Fabric hierarchy world matrix')
    transform = np.asarray(attr.Get(), dtype=float).T
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('Invalid Fabric camera transform')
    return transform


def write_sensor_audit(rgb, sensors, path, tag, *, fabric):
    rows = {}
    names = rgb.manager.camera_names[0]
    if not names or len(names) != len(sensors) or set(names) != set(sensors):
        raise ValueError('Captured and calibrated camera names differ')
    for name, camera in zip(names, rgb.manager.cameras[0], strict=True):
        sensor = sensors[name]
        if fabric:
            # Camera.get_world_pose() in pinned Isaac 5.1 reads USD, whose
            # articulated transforms stay at reset while Fabric drives RTX.
            # Read after observe() waits for rendering: this is the same
            # hierarchy matrix consumed by the active Fabric Scene Delegate.
            native = _fabric_world_transform(camera.prim_path)
            position = native[:3, 3]
            native_rotation = native[:3, :3] @ np.diag([1., -1., -1.])
        else:
            position, orientation = camera.get_world_pose(camera_axes="ros")
            position = _numpy(position)
            native_rotation = quat2mat(_numpy(orientation))
        transform = np.asarray(sensor['world_from_optical'])
        position_error = float(np.linalg.norm(transform[:3, 3] - position))
        rotation_error = float(np.max(np.abs(transform[:3, :3] - native_rotation)))
        native_intrinsic = _numpy(camera.get_intrinsics_matrix())
        intrinsic = np.asarray(sensor['intrinsic_matrix'])
        intrinsic_matches = (native_intrinsic.shape == intrinsic.shape == (3, 3)
                             and np.allclose(native_intrinsic, intrinsic, atol=1e-8, rtol=1e-5))
        rows[name] = {
            'native_position': np.asarray(position).tolist(),
            'native_rotation': native_rotation.tolist(),
            'world_from_optical': transform.tolist(),
            'intrinsic_matrix': sensor['intrinsic_matrix'],
            'native_intrinsic_matrix': native_intrinsic.tolist(),
            'position_error_m': position_error,
            'rotation_max_abs_error': rotation_error,
            'passed': position_error < .001 and rotation_error < .002 and intrinsic_matches,
        }
    with path.open('a') as stream:
        stream.write(json.dumps({'tag': tag, 'evaluator_only': True,
            'pose_backend': 'fabric' if fabric else 'usd', 'cameras': rows,
            'passed': all(row['passed'] for row in rows.values())}) + '\n')
