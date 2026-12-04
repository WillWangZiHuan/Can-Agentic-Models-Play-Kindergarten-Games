"""Free-tabletop score: hands-off, table-connected compound solids.

Connectivity uses oriented-box proximity (2 mm), not a claimed contact-force
measurement. Robot AABBs use a conservative 10 mm clearance. No complexity bonus.
"""
import itertools
from robotower.protocol import VERSION
import numpy as np

SIGNS=np.array(list(itertools.product((-1,1),repeat=3)))
CONTACT=.002
CLEARANCE=.010
STABILITY=.002


class PeakHeight:
    """Evaluator-only raw material peak, from initial observation to termination.

    Includes held, airborne and unstable pieces. Excludes the robot and the
    post-termination settling window. Never used as a reward or policy feedback.
    """
    def __init__(self):
        self.height_m = 0.
        self.physics_step = 0

    def observe(self, objects, table_z, physics_step):
        heights = [float(vertices(obj)[:, 2].max()) - table_z for obj in objects.values()]
        if not np.isfinite(heights).all():
            raise ValueError('Nonfinite peak geometry')
        height = max(heights, default=0.)
        if height > self.height_m:
            self.height_m = height
            self.physics_step = physics_step


def rotation(q):
    q=np.asarray(q,dtype=float); q=q/np.linalg.norm(q)
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def box_vertices(obj):
    R=rotation(obj['orientation_wxyz'])
    return [(SIGNS*np.array(b['size'])/2+b['center'])@R.T+obj['position']
            for b in obj['boxes']]


def vertices(obj):
    return np.concatenate(box_vertices(obj))


def adjacent(a,b):
    ra,rb=rotation(a['orientation_wxyz']),rotation(b['orientation_wxyz'])
    axes=[*ra.T,*rb.T,*[np.cross(x,y) for x in ra.T for y in rb.T]]
    axes=[a/np.linalg.norm(a) for a in axes if np.linalg.norm(a)>=1e-8]
    for pa in box_vertices(a):
        for pb in box_vertices(b):
            if all(not ((pa@axis).min()>(pb@axis).max()+CONTACT or
                        (pb@axis).min()>(pa@axis).max()+CONTACT) for axis in axes):
                return True
    return False


def components(objects):
    remaining=set(objects);groups=[]
    while remaining:
        group={remaining.pop()};queue=list(group)
        while queue:
            a=queue.pop()
            for b in list(remaining):
                if adjacent(objects[a],objects[b]):
                    group.add(b);remaining.remove(b);queue.append(b)
        groups.append(sorted(group))
    return sorted(groups)


def score(frames,robot_bounds,table_z,dt):
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(table_z):
        raise ValueError('finite positive evaluation timestep and table height required')
    if not frames or len(frames)!=len(robot_bounds):raise ValueError('synchronized evaluation frames required')
    if any(not boxes for boxes in robot_bounds):raise ValueError('robot clearance geometry required')
    if (len(frames)-1)*dt < 3-1e-6:raise ValueError('three-second evaluation required')
    names = set(frames[0])
    if not names or any(set(frame) != names for frame in frames):
        raise ValueError('identical nonempty material set required throughout evaluation')
    for boxes in robot_bounds:
        for box in boxes:
            box = np.asarray(box)
            if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[0] > box[1]):
                raise ValueError('finite ordered robot clearance bounds required')
    for frame in frames:
        for obj in frame.values():
            if not np.isfinite(vertices(obj)).all():raise ValueError('nonfinite simulated geometry')
    final=frames[-1];last=frames[-(round(1/dt)+1):]
    reports=[]
    for names in components(final):
        reasons=[]
        # Check floor connection over the entire final stability window.
        if any(abs(min(vertices(frame[n])[:,2].min() for n in names)-table_z)>CONTACT for frame in last):
            reasons.append('not_table_supported')
        if any(min(vertices(frame[n])[:,2].min() for n in names)<table_z-.003 for frame in frames):
            reasons.append('table_penetration')
        drift=max(float(np.linalg.norm(np.ptp(np.array([vertices(f[n]) for f in last]),axis=0),axis=1).max()) for n in names)
        if drift>STABILITY:reasons.append('unstable')
        clear=True
        for frame,boxes in zip(frames,robot_bounds,strict=True):
            for name in names:
                for points in box_vertices(frame[name]):
                    low,high=points.min(0),points.max(0)
                    for blo,bhi in boxes:
                        distance=np.linalg.norm(np.maximum(np.maximum(np.array(blo)-high,low-np.array(bhi)),0))
                        if distance<CLEARANCE:clear=False;break
                    if not clear:break
                if not clear:break
            if not clear:break
        if not clear:reasons.append('robot_not_clear')
        height=max(0.,min(max(vertices(f[n])[:,2].max() for n in names)-table_z for f in last))
        reports.append({'objects':names,'eligible':not reasons,'reasons':reasons,
                        'height_m':height,'max_corner_drift_m':drift})
    eligible=[r['height_m'] for r in reports if r['eligible']]
    return {'protocol':VERSION,'height_m':max(eligible,default=0.),
            'components':reports,'duration_seconds':(len(frames)-1)*dt,
            'stability_window_seconds':1.,'robot_clearance_m':CLEARANCE,
            'connectivity_tolerance_m':CONTACT,'stability_tolerance_m':STABILITY,
            'limitations':['union-of-boxes proximity connectivity; no contact-force graph',
                           'robot collision AABBs conservatively reject nearby geometry']}
