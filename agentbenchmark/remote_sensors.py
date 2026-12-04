"""Carry a public observation and its immutable PNGs on one trusted stream."""
import base64
from copy import deepcopy
import hashlib
from pathlib import Path

from robotower.observation_base import CAMERAS
from .observation import validate

VERSION = 'tabletop-inline-sensors-v1'
MAX_LINE = 8 * 1024 * 1024


def sensor_paths(packet, remote):
    step = packet['state']['interactions']
    expected = {c: Path(remote) / f'call_{step:05d}_{c}.png' for c in CAMERAS}
    if any(Path(packet['images'][c]) != p for c, p in expected.items()):
        raise ValueError('Sensor path escaped this observation')
    return expected


def pack(packet, task, remote):
    validate(packet, task, 100)
    images = {}
    for camera, path in sensor_paths(packet, remote).items():
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected a regular captured sensor file')
        data = path.read_bytes()
        if len(data) > 2 * 1024 * 1024 or not data.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Unexpected sensor PNG')
        images[camera] = {'sha256': hashlib.sha256(data).hexdigest(),
                          'data': base64.b64encode(data).decode('ascii')}
    return {'version': VERSION, 'observation': packet, 'png': images}


def unpack(envelope, task, remote, output):
    if (set(envelope) != {'version', 'observation', 'png'}
            or envelope['version'] != VERSION or set(envelope['png']) != set(CAMERAS)):
        raise ValueError('Unexpected sensor envelope')
    packet = deepcopy(envelope['observation'])
    validate(packet, task, 100)
    paths = sensor_paths(packet, remote)
    decoded = {}
    for camera in CAMERAS:
        image = envelope['png'][camera]
        if set(image) != {'sha256', 'data'}:
            raise ValueError('Unexpected sensor fields')
        data = base64.b64decode(image['data'], validate=True)
        if (len(data) > 2 * 1024 * 1024 or not data.startswith(b'\x89PNG\r\n\x1a\n')
                or hashlib.sha256(data).hexdigest() != image['sha256']):
            raise ValueError('Sensor PNG integrity failed')
        decoded[camera] = data
    # Deliver no observation until all three images have been verified and saved.
    for camera, data in decoded.items():
        path = Path(output) / paths[camera].name
        temporary = path.with_suffix('.png.part')
        temporary.write_bytes(data)
        temporary.replace(path)
        packet['images'][camera] = str(path.resolve())
    return packet
