"""Deterministic external-machine trajectories; these never control robot actions."""
import math
from .geometry import quat
from .dynamic_scenes import stadium


def train_contact_stop(pairs, vehicles):
    """An occupied vehicle holds its last target until the arm withdraws."""
    return any((a in vehicles and b.startswith('robot:')) or
               (b in vehicles and a.startswith('robot:')) for a, b in pairs)


def kicking_quaternion(yaw,angle):
    # Rz(yaw) Rx(angle), wxyz. Negative X rotation swings the foot toward -Y.
    cy,sy=math.cos(yaw/2),math.sin(yaw/2)
    cx,sx=math.cos(angle/2),math.sin(angle/2)
    return (cy*cx,cy*sx,sy*sx,sy*cx)


def target_position(scene,t):
    if not math.isfinite(t) or t < 0:
        raise ValueError('Finite nonnegative simulation time required')
    p=scene.parameters
    x,y=p['target_center_xy_m']
    return (x+p['target_amplitude_m']*math.sin(2*math.pi*t/p['target_period_s']+p['target_phase_rad']),y)


def kick_angle(scene,t):
    if not math.isfinite(t) or t<0:raise ValueError('Finite nonnegative simulation time required')
    p=scene.parameters;f=min(1.,t/p['launch_duration_s'])
    return p['kick_start_rad']+(p['kick_end_rad']-p['kick_start_rad'])*(3*f*f-2*f*f*f)


def reference_angle(p,t):
    return p["reference_amplitude_rad"]*math.sin(p["natural_angular_frequencies"][1]*t)


def motor_poses(scene,t):
    if not math.isfinite(t) or t < 0:
        raise ValueError('Finite nonnegative simulation time required')
    p=scene.parameters; bodies=scene.mapping(); result={}
    if scene.task=='train':
        for name,offset in p['motor_offsets_m'].items():
            x,y,a=stadium(offset+p['speed_m_s']*t,p['half_straight_m'],p['radius_m'],p['center_y_m'])
            result[name]=[x,y,bodies[name].position[2],*quat((0,0,1),a)]
    elif scene.task=='pendulums':
        theta=reference_angle(p,t)
        result['pendulum_0']=[*bodies['pendulum_0'].position,*quat((0,1,0),theta)]
    elif scene.task=='catch':
        for i,name in enumerate(p['kinematic']):
            # Each gate opens once, after the earlier ball has left the slide.
            elapsed=t-i*p['release_interval_s']
            fraction=min(1.,max(0.,elapsed/.25))
            b=bodies[name]
            distance=p['gate_retraction_m']*fraction
            angle=math.radians(p['slide_angle_deg'])
            result[name]=[b.position[0],b.position[1]+math.sin(angle)*distance,
                          b.position[2]-math.cos(angle)*distance,*b.q]
    elif scene.task=='goalkeeper':
        b=bodies['launcher'];angle=kick_angle(scene,t)
        result['launcher']=[*b.position,*kicking_quaternion(p['launch_yaw_rad'],angle)]
    return result
