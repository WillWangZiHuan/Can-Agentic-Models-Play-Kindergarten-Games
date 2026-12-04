"""Two evaluator-only milestones, measured on the outer control clock."""
import math

from .challenge_evaluation import angle
from .dynamic_evaluation import ball_on_spoon
from .geometry import rotation


# Each task identifies objects the hand may operate and one early physical milestone.
RULES = {
    'tower': ('material', (), 'lift'),
    'cantilever': ('material', (), 'lift'),
    'jenga': ('material', ('pusher',), 'block_out'),
    'rods': ('rod', (), 'rod_out'),
    'rocker': ('material', (), 'lift'),
    'wipe': ('dinnerware', ('cloth',), 'clean'),
    'grocery': ('grocery', (), 'lift'),
    'sweep': ('tool', (), 'collect'),
    'pedestal': (None, ('platform', 'old_0', 'new_0'), 'foot'),
    'rollers': (None, ('crate', 'roller_0', 'roller_1', 'roller_2'), 'roller'),
    'domino': (None, (), 'upright'),
    'curling': (None, (), 'stroke'),
    'catch': (None, ('cup',), 'lift'),
    'train': ('cargo', (), 'lift'),
    'goalkeeper': (None, ('paddle',), 'lift'),
    'carry': (None, ('spoon',), 'carry'),
    'push': (None, ('pusher',), 'lift'),
    'mirror': (None, ('mirror',), 'lift'),
    'bins': (None, ('splitter',), 'turn'),
    'pendulums': (None, ('pendulum_1',), 'turn'),
}


def targets(scene):
    role, names, _ = RULES[scene.task]
    objects = set(names)
    objects.update(b.name for b in scene.bodies if role and b.role == role and not b.static)
    p = scene.parameters
    if scene.task == 'domino':
        objects.update(p['initially_fallen'])
    elif scene.task == 'grocery':
        objects.update(p['items'])
        objects.update(name for name, _ in p['rim_nodes'])
    elif scene.task == 'curling':
        objects.update(p['pucks'] if p.get('stroke_mode') in ('hand', 'hand_only') else ['pusher'])
    return objects


def milestone(scene, name, start, frame, pinched, result, contacts):
    p = scene.parameters
    kind = RULES[scene.task][2]
    pose = frame.poses[name]
    if kind in ('lift', 'carry'):
        if scene.task == 'grocery' and name not in p['items']:
            return 'opened_bag' if contacts['hand_opened'] else None
        if pinched and pose[2] - start[2] >= .020:
            if kind != 'carry' or ball_on_spoon(p, frame):
                return 'lifted_20mm'
    elif kind == 'clean' and name == 'cloth' and contacts['cleaned_cells']:
        return 'cleaned_cell'
    elif kind == 'collect' and contacts['pan_collected']:
        return 'debris_in_pan'
    elif kind == 'block_out':
        if name != 'pusher' and int(name.split('_')[1]) < p['layers']:
            axis = rotation(start[3:])[:, 0]
            if abs(sum((pose[i] - start[i]) * axis[i] for i in range(2))) >= .020:
                return 'shifted_lower_block_20mm'
    elif kind == 'rod_out' and name not in contacts['rod_robot_penetrations']:
        axis = rotation(start[3:])[:, 2]
        if sum((start[i] - pose[i]) * axis[i] for i in range(2)) >= .020:
            return 'pulled_rod_20mm'
    elif kind == 'foot' and name in ('old_0', 'new_0'):
        slot = p['target_foot_xy_m']
        gain = math.dist(start[:2], slot) - math.dist(pose[:2], slot)
        if (gain if name == 'new_0' else -gain) >= .020:
            return 'moved_foot_20mm'
    elif kind == 'roller':
        if contacts['recycled']:
            return 'reused_roller'
        if name.startswith('roller_') and pinched and pose[2] - start[2] >= .020:
            return 'lifted_roller_20mm'
    elif kind == 'upright':
        old = math.acos(min(1., abs(rotation(start[3:])[2, 2])))
        new = math.acos(min(1., abs(rotation(pose[3:])[2, 2])))
        if old - new >= math.radians(15):
            return 'righted_tile_15deg'
    elif kind == 'stroke':
        for puck in result['pucks']:
            n = puck['puck']
            legal = n in result['eligible_pucks'] if 'eligible_pucks' in result else not contacts['violations']
            if (contacts['puck_strokes'].get(n) == 1 and legal
                    and puck['released'] and puck['settled']
                    and puck['distance_m'] + .020 <= math.dist(scene.mapping()[n].position[:2], p['target_center_xy_m'])):
                return 'released_forward_stroke'
    elif kind == 'turn' and abs(math.remainder(angle(pose) - angle(start), 2 * math.pi)) >= math.radians(5):
        return 'adjusted_5deg'
    return None


def process_credit(scene, trace, rows, result, contacts):
    """Call after full native replay. Scanning may stop once both credits are proven."""
    objects = targets(scene)
    credit = dict(version='process-v1', points=0, maximum=2, evidence={})
    evidence = credit['evidence']
    starts, grip_starts = {}, {}
    initial = set()
    deadline = min(trace.decision_end, scene.parameters.get('horizon_s', math.inf))
    cutoff = round(deadline / trace.dt)
    if scene.task == 'jenga':
        # Ignore a falling tower and disallow simultaneous support in the assessed prefix.
        limits = [v['tick'] for v in contacts['violations'] if v['rule'] == 'multiple_blocks_directly_supported']
        if result.get('collapse_tick') is not None:
            limits.append(result['collapse_tick'])
        cutoff = min([cutoff, *(tick - 1 for tick in limits)])
    confirmed_round = scene.task == 'jenga' and any(r['time'] <= cutoff * trace.dt for r in result['rounds'])
    for tick, row in enumerate(rows):
        if tick > cutoff:
            break
        if row['tick'] != tick or row['monitor_ready'] is not True:
            raise ValueError('Missing process contact sample')
        frame = trace.frames[tick]
        hands = {}
        for a, b in row['pairs']:
            if b in objects:
                a, b = b, a
            if a in objects and b.startswith('robot:') and b.endswith(('/link6', '/link7', '/link8')):
                arm, link = b.rsplit('/', 1)
                hands.setdefault((a, arm), set()).add(link)
        if tick == 0:
            initial = set(hands)
        initial.intersection_update(hands)
        starts = {k: starts.get(k, tick) for k in hands if k not in initial}
        grip_starts = {k: grip_starts.get(k, tick) for k in starts if {'link7', 'link8'} <= hands[k]}
        for key, first in sorted(starts.items()):
            name, arm = key
            if 'contact' not in evidence:
                evidence['contact'] = dict(target=name, arm=arm, tick=tick)
                credit['points'] = 1
            if (tick - first) * trace.dt + 1e-9 < .040:
                continue
            pinched = key in grip_starts
            sample = grip_starts[key] if pinched and RULES[scene.task][2] in ('lift', 'carry', 'roller') else first
            event = ('confirmed_placement' if confirmed_round else
                     milestone(scene, name, trace.frames[sample].poses[name], frame, pinched, result, contacts))
            if event:
                # Some milestones are proven by the audited episode reduction, not this tick.
                details = dict(event=event)
                if event not in ('cleaned_cell', 'debris_in_pan', 'opened_bag', 'released_forward_stroke',
                                 'reused_roller', 'confirmed_placement'):
                    details.update(target=name, arm=arm, first_tick=sample, tick=tick)
                evidence['milestone'] = details
                credit['points'] = 2
                return credit
    return credit
