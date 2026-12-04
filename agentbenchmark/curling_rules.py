"""Public stroke conditions and contact checks for paired tabletop curling trials."""
import math
import os



def stroke_mode(mode=None):
    if mode is None:
        mode = os.environ.get('CURLING_STROKE_MODE', 'hand_only')
    if mode not in ('pusher', 'hand', 'hand_only'):
        raise ValueError('CURLING_STROKE_MODE must be hand_only (clear table), hand or pusher (paired table)')
    return mode


RULES = {
    'pusher': 'Hold the pusher to strike the three pucks in turn. Keep the hand clear of the pucks. ',
    'hand': 'Push the three pucks in turn with the gripper. Do not strike with the pusher, pinch a puck or lift it. ',
    'hand_only': 'Push the three pucks in turn with the empty gripper. Do not pinch or lift a puck. ',
}
COMMON_RULES = ('Each puck allows one continuous stroke. Release it before its center crosses the red release line. '
                'Gaps in contact of up to 0.04 s count as part of the same stroke. Wall rebounds and collisions between pucks are allowed. '
                'Only pucks you pushed this episode can score. Their final center positions earn 3, 2, 1 or 0 ring points. All three must score for completion. '
                'You may observe and adjust after each stroke. Surface friction stays constant within an episode.')


PER_PUCK_VERSION = 'task100-v3-curling-per-puck-v1'
PUSH_DISTANCE_VERSION = 'task100-v3-curling-push-distance-v1'

PUSH_INSTRUCTIONS = {
    'hand_only': 'Push the three pucks directly with the robot arm. ',
    'hand': 'A pusher is available. Direct pushes with the arm are also allowed. ',
    'pusher': 'A pusher is available. Direct pushes with the arm are also allowed. ',
}
PUSH_RULES = ('The three pucks carry equal weight in the 100-point score. Direct arm or tool contact that moves a puck center horizontally by more than 2 mm '
              'earns 5 points per puck, once. Each pushed puck also earns 85/3 times (1 - final distance / initial distance), '
              'with the fraction clipped to [0, 1]. Measure horizontal distance from puck center to target center and use the final frame for the final position. '
              'An unpushed puck scores zero. Repeated contact and simultaneous pushes are allowed. Crossing the release line or moving at the end costs no points on this scale. '
              'The separate 0-to-9 ring score uses the original stroke rules.')


def push_distance_score(scene, trace, rows):
    """Credit a direct push once, then measure progress at the final captured pose."""
    names = scene.parameters['pucks']
    target = scene.parameters['target_center_xy_m']
    if len(set(names)) != 3 or len(names) != 3 or rows is None:
        raise ValueError('Curling requires three distinct pucks and the native contact stream')
    origins = {}
    pushed_at = {}
    previous = trace.frames[0]
    for tick, (frame, row) in enumerate(zip(trace.frames, rows, strict=True)):
        if row['tick'] != tick or row['monitor_ready'] is not True:
            raise ValueError('Incomplete curling contact stream')
        direct = set()
        bumped = set()
        for a, b in row['pairs']:
            for puck, actor in ((a, b), (b, a)):
                if puck in names:
                    if actor.startswith('robot:') or actor == 'pusher':
                        direct.add(puck)
                    elif actor in names:
                        bumped.add(puck)
        for puck in names:
            if puck in pushed_at:
                continue
            here = frame.poses[puck][:2]
            before = previous.poses[puck][:2]
            if puck in direct:
                origins.setdefault(puck, before)
            elif puck in bumped or math.dist(here, before) == 0.:
                # A later independent collision or movement after rest is not this push.
                origins.pop(puck, None)
            if puck in origins:
                travel = math.dist(origins[puck], here)
                if travel > .002 and not math.isclose(travel, .002, rel_tol=0., abs_tol=1e-15):
                    pushed_at[puck] = tick
        previous = frame
    pucks = []
    for name in names:
        initial = math.dist(trace.frames[0].poses[name][:2], target)
        final = math.dist(trace.frames[-1].poses[name][:2], target)
        if initial <= 0 or not math.isfinite(initial) or not math.isfinite(final):
            raise ValueError('Curling requires finite distances and a positive starting distance')
        pushed = name in pushed_at
        approach = min(1., max(0., 1. - final / initial)) if pushed else 0.
        pucks.append(dict(puck=name, pushed=pushed, push_tick=pushed_at.get(name),
                          initial_distance_m=initial, final_distance_m=final,
                          approach_fraction=approach, push_credit=5. if pushed else 0.,
                          approach_credit=(85./3.) * approach))
    count = len(pushed_at)
    approach_sum = sum(p['approach_fraction'] for p in pucks)
    stages = [dict(name='pushed_pucks', weight=15, measured=count, reference=3, points=5.*count),
              dict(name='final_approach', weight=85, measured=approach_sum, reference=3,
                   points=sum(p['approach_credit'] for p in pucks))]
    return dict(version=PUSH_DISTANCE_VERSION, total=round(sum(s['points'] for s in stages), 2),
                maximum=100, stages=stages, per_puck=pucks, completion_credit=0.)


def eligible_pucks(pucks, contacts):
    """Assign puck-specific fouls; missing evidence or an unassigned foul blocks all credit."""
    names = {p['puck'] for p in pucks}
    fouled = set()
    if contacts.get('missing_success_evidence') or contacts.get('coverage_complete') is False:
        return set()
    for violation in contacts['violations']:
        if violation['target'] in names:
            fouled.add(violation['target'])
        elif violation['rule'] == 'tool_not_held_during_interaction' and contacts.get('unheld_tool_pucks'):
            fouled.update(contacts['unheld_tool_pucks'])
        else:
            return set()
    return {p['puck'] for p in pucks if p['puck'] not in fouled
            and contacts['puck_strokes'].get(p['puck']) == 1 and p['released'] and p['settled']}


def robot_contact_normals(row, target):
    """Actual contact normals oriented consistently toward the same target actor."""
    for event in row.get('events', []):
        actors = event.get('actors', [])
        if not event.get('actual_contact') or target not in actors:
            continue
        i = actors.index(target)
        hand = actors[1-i]
        if not hand.startswith('robot:'):
            continue
        for point in event.get('points', []):
            if point['separation_m'] > 0 and not math.hypot(*point['impulse_Ns']):
                continue
            sign = 1 if i == 0 else -1
            yield hand, tuple(sign*x for x in point['normal_world'])


def pusher_gripped(row):
    normals = {}
    for finger,normal in robot_contact_normals(row, 'pusher'):
        if finger.endswith(('/link7','/link8')):
            normals.setdefault(finger,[]).append(normal)
    return any(sum(x*y for x,y in zip(a,b)) < -.5
               for finger,first in normals.items() if finger.endswith('/link7')
               for a in first for b in normals.get(finger[:-1]+'8',[]))


def inspect_hand_stroke(scene, frame, puck, row):
    """Detect carrying and opposing contacts without forbidding two adjacent fingertips."""
    from .geometry import corners
    rink = scene.mapping()['rink']
    surface = rink.position[2] + rink.parts[0].size[2] / 2
    if corners(scene.mapping()[puck], frame.poses[puck])[:, 2].min() > surface + .002:
        return 'puck_lifted_by_hand'
    normals = []
    for hand,(nx,ny,_) in robot_contact_normals(row, puck):
        horizontal = math.hypot(nx, ny)
        if horizontal < .7:
            continue
        direction = (nx / horizontal, ny / horizontal)
        if any(other != hand and x*direction[0]+y*direction[1] < -.5 for other,x,y in normals):
            return 'puck_pinched_by_hand'
        normals.append((hand, *direction))
    return None
