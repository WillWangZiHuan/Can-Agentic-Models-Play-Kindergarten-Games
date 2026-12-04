"""SI units. Analytic primitives, explicit poses, and conservative geometry checks."""
from dataclasses import dataclass, asdict, field
import itertools
import math
import numpy as np


def quat(axis, angle):
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    return (math.cos(angle / 2), *(a * math.sin(angle / 2)))


def rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-5:
        raise ValueError('Expected a finite unit wxyz quaternion')
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass
class Part:
    kind: str
    size: tuple  # box xyz; sphere (radius,); cylinder (radius, height), local Z axis
    center: tuple = (0., 0., 0.)
    q: tuple = (1., 0., 0., 0.)

    density_override: float | None = None

    def mass_inertia(self, density):
        if self.density_override is not None:
            density = self.density_override
        s = np.asarray(self.size)
        if density <= 0 or not np.isfinite(density) or not np.isfinite(s).all() or np.any(s <= 0):
            raise ValueError('Positive finite geometry and density required')
        if self.kind == 'box' and len(s) == 3:
            m = float(np.prod(s) * density)
            diag = m / 12 * (np.sum(s*s) - s*s)
        elif self.kind == 'sphere' and len(s) == 1:
            r, = s
            m = float(4 / 3 * np.pi * r**3 * density)
            diag = np.full(3, 2 / 5 * m * r*r)
        elif self.kind == 'cylinder' and len(s) == 2:
            r, h = s
            m = float(np.pi * r*r*h*density)
            diag = np.array([m*(3*r*r+h*h)/12]*2 + [m*r*r/2])
        else:
            raise ValueError('Unsupported primitive or size')
        R = rotation(self.q)
        return m, R @ np.diag(diag) @ R.T

    def half(self):
        if self.kind == 'box': return np.array(self.size)/2
        if self.kind == 'sphere': return np.repeat(self.size[0], 3)
        return np.array([self.size[0], self.size[0], self.size[1]/2])


@dataclass
class Body:
    name: str
    parts: list[Part]
    position: tuple
    q: tuple = (1., 0., 0., 0.)
    density: float = 600.
    static: bool = False
    color: tuple = (.69, .49, .28)
    friction: float = .6
    role: str = 'material'

    bore_radius: float = 0.  # Coaxial bore inside a single cylindrical roller.

    def mass_properties(self):
        if self.bore_radius:
            if len(self.parts)!=1 or self.parts[0].kind!='cylinder':
                raise ValueError('A cylindrical bore requires one cylinder')
            part=self.parts[0]
            outer,length=part.size
            inner=self.bore_radius
            if not 0<inner<outer:
                raise ValueError('Bore must be smaller than the outer radius')
            mass=math.pi*(outer**2-inner**2)*length*self.density
            radial=outer**2+inner**2
            tensor=np.diag([mass*(3*radial+length**2)/12]*2+[mass*radial/2])
            basis=rotation(part.q)
            return mass,np.asarray(part.center),basis@tensor@basis.T
        masses, tensors = zip(*(p.mass_inertia(self.density) for p in self.parts))
        centers = np.array([p.center for p in self.parts])
        m = float(sum(masses))
        com = np.average(centers, axis=0, weights=masses)
        I = np.zeros((3, 3))
        for mass, tensor, center in zip(masses, tensors, centers):
            d = center-com
            I += tensor + mass*(np.dot(d, d)*np.eye(3)-np.outer(d, d))
        return m, com, I


@dataclass
class Scene:
    task: str
    name: str
    bodies: list[Body]
    parameters: dict = field(default_factory=dict)
    joints: list[dict] = field(default_factory=list)

    def mapping(self): return {b.name: b for b in self.bodies}

    def to_dict(self):
        data=asdict(self)
        for body in data['bodies']:
            for part in body['parts']:
                if part['density_override'] is None:
                    del part['density_override']
            if not body['bore_radius']:
                del body['bore_radius']
        return {'schema': 'tabletop-scene-v1', 'status': 'development_unvalidated',
                'units': 'metres_kg_seconds', 'frame': 'tabletop_relative_z_up',
                'world_tabletop_z_m': .765, **data}


def obbs(body, pose=None):
    pos, q = (body.position, body.q) if pose is None else (pose[:3], pose[3:])
    R = rotation(q)
    return [(np.asarray(pos)+R@np.asarray(p.center),
             np.eye(3) if p.kind == 'sphere' else R@rotation(p.q), p.half()) for p in body.parts]


SIGNS = np.array(list(itertools.product((-1, 1), repeat=3)))


def corners(body, pose=None):
    # Sphere/cylinder use enclosing boxes: conservative, never exact collision tests.
    return np.concatenate([SIGNS*h@R.T+c for c, R, h in obbs(body, pose)])


def xy_distance(body, pose, center):
    """Distance from a point to the union of projected conservative part boxes.

    Unlike an XY AABB, this respects diagonal extraction from a circular tube.
    """
    closest = float('inf')
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    for c, R, h in obbs(body, pose):
        points = sorted(set(map(tuple, (SIGNS*h@R.T+c)[:, :2]-center)))
        lower, upper = [], []
        for sequence, hull in ((points, lower), (reversed(points), upper)):
            for point in sequence:
                while len(hull) >= 2 and cross(hull[-2], hull[-1], point) <= 0:
                    hull.pop()
                hull.append(point)
        polygon = np.asarray(lower[:-1]+upper[:-1])
        edges = list(zip(polygon, np.roll(polygon,-1,axis=0)))
        if all(cross(a,b,(0.,0.)) >= -1e-14 for a,b in edges):
            return 0.
        for a,b in edges:
            d = b-a
            t = np.clip(-a@d/(d@d),0.,1.)
            closest = min(closest,float(np.linalg.norm(a+t*d)))
    return closest


def box_gap(a, b):
    ca, ra, ha = a; cb, rb, hb = b
    axes = np.concatenate((ra.T, rb.T,
                           np.cross(ra.T[:, None, :], rb.T[None, :, :]).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=1)
    keep = lengths > 1e-10
    axes = axes[keep] / lengths[keep, None]
    return float(np.max(np.abs(axes@(cb-ca)) - np.abs(axes@ra)@ha - np.abs(axes@rb)@hb))


def adjacent(a, pa, b, pb, tolerance=.001):
    return any(box_gap(x, y) <= tolerance for x in obbs(a, pa) for y in obbs(b, pb))
