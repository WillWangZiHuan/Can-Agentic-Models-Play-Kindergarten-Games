"""Isolated researcher audit. Never consumed by policy, planner or controller."""
import json
import numpy as np
from transforms3d.quaternions import quat2mat


def write_sensor_audit(rgb, sensors, path, tag):
    rows = {}
    for i, (name, sensor) in enumerate(sensors.items()):
        camera = rgb.manager.cameras[0][i]
        position, orientation = camera.get_world_pose(camera_axes="ros")
        T = np.asarray(sensor['world_from_optical'])
        position_error = float(np.linalg.norm(T[:3, 3] - np.asarray(position)))
        rotation_error = float(np.max(np.abs(T[:3, :3] - quat2mat(orientation))))
        rows[name] = {'native_position':np.asarray(position).tolist(),
                      'native_rotation':quat2mat(orientation).tolist(),
                      'world_from_optical':T.tolist(),
                      'intrinsic_matrix':sensor['intrinsic_matrix'],
                      'native_intrinsic_matrix':np.asarray(camera.get_intrinsics_matrix()).tolist(),
                      'position_error_m': position_error, 'rotation_max_abs_error': rotation_error,
                      'passed': position_error < .001 and rotation_error < .002}
    with path.open('a') as stream:
        stream.write(json.dumps({'tag':tag, 'evaluator_only':True, 'cameras':rows,
                                 'passed':all(row['passed'] for row in rows.values())})+'\n')
