import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agentbenchmark.sensor_audit import write_sensor_audit
import agentbenchmark.sensor_audit as audit_module


@pytest.mark.parametrize('tensor', [False, True])
@pytest.mark.parametrize('fabric', [False, True])
@pytest.mark.parametrize('offset,focal_error,passed', [(0., 0., True), (.01, 0., False), (0., 1., False)])
def test_camera_audit_uses_active_native_transform_store(tmp_path, monkeypatch, fabric, offset, focal_error, passed, tensor):
    class DeviceTensor:
        def __init__(self, value): self.value = value
        def detach(self): return self
        def cpu(self): return self.value
        def __array__(self, *args): raise RuntimeError('Device tensor needs CPU transfer')
    def wrap(value): return DeviceTensor(value) if tensor else value
    position = np.array([.3, -.2, .9])
    rotation = Rotation.from_euler('xyz', [.3, -.4, .8])
    optical = rotation.as_matrix() @ np.diag([1., -1., -1.])
    calls = []

    def fabric_pose(prim_path):
        calls.append(('fabric', prim_path))
        result = np.eye(4)
        result[:3, :3] = rotation.as_matrix()
        result[:3, 3] = position
        return result

    def usd_pose(*, camera_axes):
        calls.append(('usd', camera_axes))
        return wrap(position), wrap(Rotation.from_matrix(optical).as_quat()[[3, 0, 1, 2]])

    monkeypatch.setattr(audit_module, '_fabric_world_transform', fabric_pose)
    camera = SimpleNamespace(prim_path='/World/robot/camera', get_world_pose=usd_pose,
                             get_intrinsics_matrix=lambda: wrap(np.eye(3)))
    rgb = SimpleNamespace(manager=SimpleNamespace(cameras=[[camera]], camera_names=[['wrist']]))
    transform = np.eye(4)
    transform[:3, :3] = optical
    transform[:3, 3] = position + [offset, 0., 0.]
    intrinsic = np.eye(3)
    intrinsic[0, 0] += focal_error
    sensors = {'wrist': {'world_from_optical': transform.tolist(), 'intrinsic_matrix': intrinsic.tolist()}}
    path = tmp_path / 'audit.jsonl'
    write_sensor_audit(rgb, sensors, path, 'call_1', fabric=fabric)
    result = json.loads(path.read_text())
    assert result['passed'] is passed
    assert result['evaluator_only'] is True
    assert result['pose_backend'] == ('fabric' if fabric else 'usd')
    assert calls == ([('fabric', camera.prim_path)] if fabric else [('usd', 'ros')])
