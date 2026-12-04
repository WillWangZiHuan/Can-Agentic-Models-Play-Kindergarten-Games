"""Uniform-density unions of disjoint boxes. All parts start flat.

Each union is one rigid body, with origin at local bounding-box bottom-center.
No hinge, connector, snap or hidden mass is involved.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Box:
    size: tuple
    center: tuple

DENSITY = 800.  # declared development material, kg/m^3
SHAPES = {
    'block': (Box((.035,.035,.035),(0,0,.0175)),),
    'bar': (Box((.100,.025,.025),(0,0,.0125)),),
    'plate': (Box((.100,.060,.012),(0,0,.006)),),
    'ell': (Box((.100,.025,.025),(0,-.020,.0125)),
            Box((.025,.040,.025),(.0375,.0125,.0125))),
    'tee': (Box((.075,.025,.025),(-.0125,-.020,.0125)),
            Box((.025,.080,.025),(.0375,0,.0125))),
}
MATERIAL_VERSION = 'asymmetric-v3-no-step'
ASYMMETRIC = ('ell','tee')
COLORS = {'block':(.8,.3,.15),'bar':(.1,.7,.4),'plate':(.1,.5,.9),
          'ell':(.85,.65,.12),'tee':(.18,.65,.75)}

def shape(kind):
    return SHAPES[kind]

def mass(kind):
    return DENSITY*sum(float(np.prod(b.size)) for b in shape(kind))

def bounds(boxes):
    return [[min(b.center[i]-b.size[i]/2 for b in boxes) for i in range(3)],
            [max(b.center[i]+b.size[i]/2 for b in boxes) for i in range(3)]]


SIZES = {kind: tuple(np.array(bounds(boxes)[1])-bounds(boxes)[0])
         for kind,boxes in SHAPES.items()}


def mass_properties(boxes, total_mass):
    volumes = np.array([np.prod(b.size) for b in boxes], dtype=float)
    weights = total_mass*volumes/volumes.sum()
    center = np.average([b.center for b in boxes], axis=0, weights=weights)
    inertia = np.zeros((3,3))
    for b,w in zip(boxes,weights,strict=True):
        x,y,z = b.size
        d = np.asarray(b.center)-center
        inertia += w*(np.diag([y*y+z*z,x*x+z*z,x*x+y*y])/12 +
                      np.dot(d,d)*np.eye(3)-np.outer(d,d))
    return center, inertia


def describe(kind):
    boxes = shape(kind)
    com,inertia = mass_properties(boxes,mass(kind))
    return {'kind':kind,'material_version':MATERIAL_VERSION,'size':list(SIZES[kind]),
            'boxes':[{'size':list(b.size),'center':list(b.center)} for b in boxes],
            'mass_kg':mass(kind),'center_of_mass_local':com.tolist(),
            'inertia_local_kg_m2':inertia.tolist(),'density_kg_m3':DENSITY}


def inventory():
    parts=[(f'block_{i}','block',(-.34+.08*i,-.29)) for i in range(4)]
    parts += [('ell_0','ell',(-.04,-.14)),
              ('tee_0','tee',(-.44,-.29))]
    for name,kind,x in [('bar_0','bar',-.42),('bar_1','bar',-.24),
                        ('plate_1','plate',.12)]:
        parts.append((name,kind,(x,-.40)))
    parts.append(('plate_0','plate',(.12,-.14)))
    parts.append(('ell_1','ell',(.12,-.27)))
    return parts
