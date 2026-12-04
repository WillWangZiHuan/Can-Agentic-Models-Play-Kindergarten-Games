"""Prebuilt Jenga and a graspable physical pusher; dimensions in metres.

Development material parameters, not a calibrated replica of a commercial set.
Each block and the complete pusher are independent dynamic rigid bodies.
"""
import math
import numpy as np
from robotower.materials import Box, bounds, mass_properties

VERSION = 'jenga-pusher-v1'
LAYERS = 18
BLOCK_SIZE = (.075, .025, .015)
GAP = .0004
CENTER = (0., -.16)
DENSITY = 600.
FRICTION = .6
SHAPES = {
    'jenga_block': (Box(BLOCK_SIZE, (0., 0., BLOCK_SIZE[2]/2)),),
    'pusher': (Box((.040, .025, .020), (-.040, 0., .010)),
               Box((.080, .006, .006), (.020, 0., .010))),
}


def describe(kind):
    boxes = SHAPES[kind]
    density = DENSITY if kind == 'jenga_block' else 800.
    mass = density*sum(np.prod(b.size) for b in boxes)
    com, inertia = mass_properties(boxes, mass)
    low, high = np.asarray(bounds(boxes))
    return {'kind': kind, 'material_version': VERSION, 'size': (high-low).tolist(),
            'boxes': [{'size': list(b.size), 'center': list(b.center)} for b in boxes],
            'mass_kg': float(mass), 'center_of_mass_local': com.tolist(),
            'inertia_local_kg_m2': inertia.tolist(), 'density_kg_m3': density}


def layout():
    """Initial poses only; no reset, extraction or placement teleport operation."""
    result = []
    for layer in range(LAYERS):
        angle = (layer % 2)*math.pi/2
        quat = [math.cos(angle/2), 0., 0., math.sin(angle/2)]
        for slot in range(3):
            offset = (slot-1)*(BLOCK_SIZE[1]+GAP)
            xy = [CENTER[0]-math.sin(angle)*offset,
                  CENTER[1]+math.cos(angle)*offset]
            result.append({'name': f'jenga_{layer+1:02d}_{slot+1}',
                           'kind': 'jenga_block', 'layer': layer+1, 'slot': slot+1,
                           'position': [*xy, layer*BLOCK_SIZE[2]+.0001],
                           'orientation_wxyz': quat})
    result.append({'name': 'pusher', 'kind': 'pusher',
                   'position': [-.22, -.32, .002],
                   'orientation_wxyz': [1., 0., 0., 0.]})
    return result
