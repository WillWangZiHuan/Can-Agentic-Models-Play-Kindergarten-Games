"""Encoder-based URDF kinematics; no scene or rigid-body state access."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from transforms3d.euler import euler2mat
from transforms3d.axangles import axangle2mat

class RobotGeometry:
    def __init__(self, urdf):
        root = ET.parse(Path(urdf)).getroot()
        self.joints = []
        children = set()
        for joint in root.findall('joint'):
            origin = joint.find('origin')
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                transform[:3, :3] = euler2mat(*np.fromstring(origin.get('rpy', '0 0 0'), sep=' '))
            axis = joint.find('axis')
            direction = np.fromstring(axis.get('xyz', '1 0 0') if axis is not None else '1 0 0', sep=' ')
            child = joint.find('child').get('link')
            self.joints.append((joint.get('name'), joint.get('type'),
                                joint.find('parent').get('link'), child, transform, direction))
            children.add(child)
        bases = {link.get('name') for link in root.findall('link')}-children
        if len(bases) != 1:
            raise ValueError('URDF must have exactly one root')
        self.root = bases.pop()

    def poses(self, positions):
        poses = {self.root: np.eye(4)}
        pending = list(self.joints)
        while pending:
            ready = [joint for joint in pending if joint[2] in poses]
            if not ready:
                raise ValueError('URDF has a disconnected joint graph')
            for joint in ready:
                name, kind, parent, child, origin, axis = joint
                motion = np.eye(4)
                if kind != 'fixed':
                    value = float(positions[name])
                    if not np.isfinite(value):
                        raise ValueError(f'Nonfinite joint: {name}')
                    if kind == 'prismatic':
                        motion[:3, 3] = axis*value
                    elif kind in ('revolute', 'continuous'):
                        motion[:3, :3] = axangle2mat(axis, value)
                    else:
                        raise ValueError(f'Unsupported joint type: {kind}')
                poses[child] = poses[parent] @ origin @ motion
                pending.remove(joint)
        return poses
