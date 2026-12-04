"""Attribution of a moving pile to a physically held brush, before pan custody."""
import numpy as np

from .geometry import rotation



class SweepGrips:
    """Track opposing fingers on each handle and the arm that owns each grip."""

    def __init__(self, scene, dt):
        self.dt = dt
        self.handles = scene.parameters['sweep_handle_colliders']
        self.contacts = {tool: set() for tool in self.handles}
        self.last_pinch = {tool: {} for tool in self.handles}

    def update(self, row, neighbors):
        for event in row.get('events', ()):
            a, b = event['actors']
            if a in self.handles:
                tool, finger, index = a, b, 0
            elif b in self.handles:
                tool, finger, index = b, a, 1
            else:
                continue
            if not finger.startswith('robot:') or not finger.endswith(('/link7', '/link8')):
                continue
            colliders = event['colliders']
            if colliders[index].rsplit('/', 1)[-1] != self.handles[tool]:
                continue
            key = (finger, colliders[1-index])
            if event.get('actual_contact'):
                self.contacts[tool].add(key)
            else:
                self.contacts[tool].discard(key)

        tick = row['tick']
        owners = {}
        supported = {}
        for tool, contacts in self.contacts.items():
            body_fingers = neighbors.get(tool, ())
            contacts.difference_update({key for key in contacts if key[0] not in body_fingers})
            fingers = {finger for finger, _ in contacts}
            current = {f.rsplit('/', 1)[0] for f in fingers if f.endswith('/link7') and f[:-1] + '8' in fingers}
            if current:
                self.last_pinch[tool] = dict.fromkeys(current, tick)
            # Suppress brief contact-report dropouts after an established pinch.
            # An arm taking over the handle immediately supersedes the old arm.
            recent = {arm for arm, last in self.last_pinch[tool].items() if (tick-last)*self.dt <= .040 + 1e-9}
            owners[tool] = current or recent
            # A new stroke still needs two fingers on the tool. One may briefly
            # graze the adjacent shell while its mate stays on the actual handle.
            supported[tool] = {arm for arm in owners[tool] if arm+'/link7' in body_fingers
                               and arm+'/link8' in body_fingers
                               and (arm+'/link7' in fingers or arm+'/link8' in fingers)}
        distinct = any(brush != pan for brush in supported['brush'] for pan in supported['dustpan'])
        brush_held = any(brush != pan for brush in owners['brush'] for pan in owners['dustpan'])
        return distinct, brush_held, bool(owners['dustpan'])


class BrushPushes:
    def __init__(self, scene, dt):
        self.dt = dt
        self.grips = SweepGrips(scene, dt) if 'sweep_handle_colliders' in scene.parameters else None
        self.mass = {n: scene.mapping()[n].mass_properties()[0] for n in scene.parameters['debris']}
        self.pan_load = None
        if scene.parameters.get('sweep_pan_load_protocol') == 'supported-pile-v1':
            from .sweep_pan_load import PanLoad
            self.pan_load = PanLoad(scene, dt, self.mass)
        brush = scene.mapping()['brush']
        self.bristles = {name: np.asarray(brush.parts[int(name.removeprefix('shape_'))].center)
                         for name in scene.parameters['brush_bristle_colliders']}
        self.previous = None
        self.active = {}
        self.evidence = {}

    def update(self, frame, row, neighbors, brush_held, pan_held):
        """Return crumbs that a bristle stroke is still pushing toward the pan."""
        previous, self.previous = self.previous, frame
        if previous is None or not brush_held or not pan_held:
            self.active.clear()
            return set()

        pan = np.asarray(frame.poses['dustpan'][:2])
        advancing = {}
        for name in self.mass:
            near = neighbors.get(name, ())
            if any(n not in self.mass and n not in ('brush','dustpan','table') for n in near):
                continue
            xyz = frame.poses[name][:3]
            # The dustpan lip must be at the working surface. An impact in the
            # bin or while carrying a raised pan cannot originate a new pickup.
            if xyz[2] > .030 or frame.poses['dustpan'][2] > .018:
                continue
            direction = pan - xyz[:2]
            distance = np.linalg.norm(direction)
            if distance < .001:
                continue
            direction = direction / distance
            displacement = (np.asarray(xyz[:2]) - previous.poses[name][:2]) @ direction
            advancing[name] = (direction, float(displacement))

        cur_brush = frame.poses['brush']; old_brush = previous.poses['brush']
        tip_translation = np.subtract(cur_brush[:2], old_brush[:2])
        tip_rotation = (rotation(cur_brush[3:]) - rotation(old_brush[3:]))[:2]
        edges = {}
        for event in row.get('events', ()):
            if not event.get('actual_contact'):
                continue
            a, b = event['actors']
            if not ((a == 'brush' or a in self.mass) and (b == 'brush' or b in self.mass)):
                continue
            impulse = np.sum([p['impulse_Ns'][:2] for p in event['points']], axis=0)
            for src, dst, sign, index in ((b, a, 1, 1), (a, b, -1, 0)):
                if dst not in advancing or advancing[dst][1] < .002 * self.dt:
                    continue
                if src == 'brush':
                    collider = event['colliders'][index].rsplit('/', 1)[-1]
                    if collider not in self.bristles:
                        continue
                    tip_motion = tip_translation + tip_rotation @ self.bristles[collider]
                    if tip_motion @ advancing[dst][0] < .002 * self.dt:
                        continue
                direction = advancing[dst][0]
                projected = float(sign * (impulse @ direction))
                if projected >= self.mass[dst] * .001 and projected >= .35 * np.linalg.norm(impulse):
                    key = (src, dst)
                    edges[key] = max(projected, edges.get(key, 0.))

        tick = row['tick']
        # Give a contact manifold 40 ms to refresh. A crumb already moved by
        # the stroke may coast into the lip for 250 ms only while continuing
        # to close the distance every tick without a foreign contact.
        last = {}
        for name, state in self.active.items():
            if name not in advancing or advancing[name][1] < -.00002:
                continue
            age = (tick - state['last_force_tick']) * self.dt
            coasting = state['travel'] >= .001 and advancing[name][1] >= .002 * self.dt
            if age <= .040 + 1e-9 or (age <= .250 + 1e-9 and coasting):
                last[name] = state
        reached = {n: s['path'] for n, s in last.items() if advancing[n][1] >= .002 * self.dt}
        reached['brush'] = ('brush',)
        driven = {}
        for _ in range(len(edges) + 1):
            changed = False
            for (src, dst), impulse in edges.items():
                if src not in reached or dst in reached[src]:
                    continue
                path = (*reached[src], dst)
                if dst in driven and len(driven[dst][0]) <= len(path):
                    continue
                driven[dst] = (path, impulse)
                reached[dst] = path
                changed = True
            if not changed:
                break

        accepted = set()
        self.active = {}
        for name in set(last) | set(driven):
            step = max(0., advancing[name][1])
            old = last.get(name)
            if name in driven:
                path, impulse = driven[name]
                state = dict(path=path, last_force_tick=tick, travel=step + (old['travel'] if old else 0.),
                             start_tick=old['start_tick'] if old else tick, impulse=impulse)
            else:
                state = {**old, 'travel': old['travel'] + step}
            self.active[name] = state
            if state['travel'] >= .001:
                accepted.add(name)
                self.evidence.setdefault(name, dict(tick=tick, path=list(state['path']),
                    start_tick=state['start_tick'], displacement_toward_pan_m=state['travel'],
                    last_impulse_toward_pan_Ns=state['impulse']))
        return accepted
