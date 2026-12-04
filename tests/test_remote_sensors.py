"""Sensor delivery must be complete, scoped to one reply, and byte-exact."""
from copy import deepcopy
from pathlib import Path
import base64
import json

from PIL import Image
import pytest

from test_session import PhysicsFixture
from agentbenchmark.remote_sensors import pack, unpack, MAX_LINE
from robotower.observation_base import CAMERAS


@pytest.fixture
def captured(tmp_path):
    remote = tmp_path / 'remote'
    local = tmp_path / 'local'
    remote.mkdir(); local.mkdir()
    packet = PhysicsFixture('rocker', 100).observe('ready')
    for i, camera in enumerate(CAMERAS):
        path = remote / f'call_00000_{camera}.png'
        Image.new('RGB', (640, 480), (i * 70, 40, 180)).save(path)
        packet['images'][camera] = str(path)
    return packet, remote, local


def test_three_original_images_and_public_packet_round_trip(captured):
    packet, remote, local = captured
    envelope = pack(packet, 'rocker', remote)
    assert len(json.dumps(envelope).encode()) < MAX_LINE
    result = unpack(envelope, 'rocker', remote, local)
    assert {k:v for k,v in result.items() if k != 'images'} == {k:v for k,v in packet.items() if k != 'images'}
    for camera in CAMERAS:
        assert Path(result['images'][camera]).read_bytes() == Path(packet['images'][camera]).read_bytes()


@pytest.mark.parametrize('fault', ['missing_camera', 'corrupt_png', 'wrong_hash', 'extra_truth', 'wrong_step'])
def test_failed_delivery_saves_no_images(captured, fault):
    packet, remote, local = captured
    envelope = pack(packet, 'rocker', remote)
    camera = CAMERAS[-1]
    if fault == 'missing_camera': del envelope['png'][camera]
    elif fault == 'corrupt_png': envelope['png'][camera]['data'] = base64.b64encode(b'broken').decode()
    elif fault == 'wrong_hash': envelope['png'][camera]['sha256'] = '0' * 64
    elif fault == 'extra_truth': envelope['observation']['score'] = 1
    elif fault == 'wrong_step': envelope['observation']['images'][camera] = str(remote / f'call_00001_{camera}.png')
    with pytest.raises(ValueError): unpack(envelope, 'rocker', remote, local)
    assert not list(local.iterdir())


def test_rejects_sensor_path_outside_observation(captured, tmp_path):
    packet, remote, _ = captured
    packet['images'][CAMERAS[0]] = str(tmp_path / 'secret.png')
    with pytest.raises(ValueError): pack(packet, 'rocker', remote)


def test_rejects_symlink_at_expected_sensor_path(captured):
    packet, remote, _ = captured
    path = Path(packet['images'][CAMERAS[0]])
    original = path.with_suffix('.original.png')
    path.rename(original); path.symlink_to(original)
    with pytest.raises(ValueError): pack(packet, 'rocker', remote)
