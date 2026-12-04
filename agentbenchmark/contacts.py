"""Evaluator-only contact stream and development rule checks."""
import gzip
import json
import math


def _supported_materials(pairs, support, materials):
    neighbors = {}
    names = materials | {support}
    for pair in pairs:
        normalized = []
        for actor in pair:
            if actor.startswith('fixture:'):
                parts=actor.split('/')
                actor = 'table' if 'table' in names and 'Table' in parts else next((part for part in parts if part in names), actor)
            normalized.append(actor)
        a, b = normalized
        if a in names and b in names:
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
    reached = {support}
    remaining = [support]
    while remaining:
        new = neighbors.get(remaining.pop(), set()) - reached
        reached.update(new)
        remaining.extend(new)
    return reached - {support}


def _rod_robot_overlaps(row, bodies):
    """Depths above half the actual cylindrical handle or shaft radius at this tick."""
    overlaps = {}
    for event in row.get('events', []):
        if not event.get('actual_contact'):
            continue
        actors = event['actors']
        for i, rod in enumerate(actors):
            link = actors[1-i]
            if rod not in bodies or bodies[rod].role != 'rod' or not link.startswith('robot:'):
                continue
            collider = event['colliders'][i].rsplit('/', 1)[-1]
            shape = int(collider.removeprefix('shape_'))
            radius = bodies[rod].parts[shape].size[0]
            depth = max((-p['separation_m'] for p in event['points']), default=0.)
            if depth > radius / 2:
                key = (rod, link, shape)
                overlaps[key] = max(overlaps.get(key, 0.), depth)
    return overlaps


def audit_contacts(scene, rows, frame_count, decision_tick, trigger_tick=None, *, dt=None):
    """Require continuous coverage; a missing contact monitor is not zero contact."""
    bodies = scene.mapping()
    violations = []
    trigger_targets = set()
    chain_ticks = []
    order = scene.parameters['order'] if scene.task == 'domino' else []
    support_window = {'tower': 1., 'cantilever': 1., 'rocker': 3., 'rods': 1.}.get(scene.task)
    check_support = support_window is not None and dt is not None
    if check_support:
        role='rod' if scene.task=='rods' else 'material'
        root='table' if scene.task in ('tower','rods') else scene.parameters['support']
        materials = {n for n,b in bodies.items() if b.role == role}
        supported = materials.copy()
        first_tick = frame_count - 1 - math.floor((support_window + 1e-7) / dt)
    rod_overlap_runs={}
    rod_overlap_evidence={}

    count = 0
    for row in rows:
        if row["tick"] != count or row["monitor_ready"] is not True:
            raise ValueError("Incomplete contact coverage")
        if check_support and count >= first_tick:
            supported &= _supported_materials(row['pairs'], root, materials)
        if scene.task=='rods' and dt is not None:
            overlaps = _rod_robot_overlaps(row, bodies)
            rod_overlap_runs = {key: rod_overlap_runs.get(key, 0) + 1 for key in overlaps}
            for key, depth in overlaps.items():
                rod, link, shape = key
                diameter = 2 * bodies[rod].parts[shape].size[0]
                if rod_overlap_runs[key] * dt + 1e-9 >= .04 or depth > diameter:
                    previous = rod_overlap_evidence.get(rod)
                    if previous is None or depth > previous['depth_m']:
                        rod_overlap_evidence[rod] = dict(tick=count, link=link, part=shape, depth_m=depth)
        if order and trigger_tick is not None and count >= trigger_tick and len(chain_ticks) < len(order):
            pairs = {frozenset(pair) for pair in row["pairs"]}
            while len(chain_ticks) < len(order):
                i = len(chain_ticks)
                predecessor = order[i-1] if i else 'trigger'
                if {predecessor, order[i]} not in pairs:
                    break
                chain_ticks.append(count)
        touched = set()
        for pair in row["pairs"]:
            if len(pair) != 2 or not all(isinstance(x, str) for x in pair):
                raise ValueError("Invalid contact pair")
            for actor, target in (pair, pair[::-1]):
                if actor == "trigger":
                    trigger_targets.add(target)
                    if trigger_tick is None or count < trigger_tick or target != scene.parameters["order"][0]:
                        violations.append({"tick": count, "rule": "trigger_wrong_contact", "target": target})
                if not actor.startswith("robot:") and not (actor in bodies and bodies[actor].role == "tool"):
                    continue
                if target not in bodies:
                    continue
                if scene.task == "rods" and bodies[target].role == "ball":
                    violations.append({"tick": count, "rule": "direct_ball_contact", "target": target})
                if scene.task == "rocker" and target == "deck":
                    violations.append({"tick": count, "rule": "platform_bracing", "target": target})
                if scene.task == "jenga" and bodies[target].role == "material":
                    touched.add(target)
                if scene.task == "domino" and trigger_tick is not None and count >= trigger_tick:
                    violations.append({"tick": count, "rule": "robot_contact_during_propagation", "target": target})
        if scene.task == "jenga" and len(touched) > 1:
            violations.append({"tick": count, "rule": "multiple_blocks_directly_supported", "targets": sorted(touched)})
        count += 1
    if count != frame_count or not 0 <= decision_tick < count:
        raise ValueError("Contact/physics trace lengths disagree")
    if trigger_tick is not None and not decision_tick < trigger_tick < count:
        raise ValueError("Invalid trigger clock")
    return {**({"domino_contact_chain_ticks": chain_ticks} if order else {}),
            **({'rod_robot_penetrations':rod_overlap_evidence} if scene.task=='rods' else {}),
            **({"settled_contact_supported": sorted(supported)} if check_support else {}),
            "coverage_complete": True, "frames": count, "violations": violations,
            "trigger_contact_observed": bool(trigger_targets),
            "rule_status": "development; contact reporting and thresholds require native acceptance",
            "jenga_limit": "detects simultaneous direct support of multiple blocks; single-contact intent is not inferred"}


def replay_contacts(scene,trace,path,clock=None):
    from .dynamic_scenes import NAMES as dynamic
    from .household_scenes import NAMES as household
    from .challenge_scenes import NAMES as challenges
    if scene.task in dynamic:
        from .dynamic_contacts import audit_run
        return audit_run(scene,trace,path,clock)
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        rows=(json.loads(line) for line in stream)
        if scene.task in household:
            from .household_evaluation import audit
            return audit(scene,trace,rows)
        if scene.task in challenges:
            from .challenge_evaluation import audit
            return audit(scene,trace,rows)
        return audit_contacts(scene,rows,len(trace.frames),round(trace.decision_end/trace.dt),
                              None if trace.trigger_time is None else round(trace.trigger_time/trace.dt), dt=trace.dt)


class NativeContacts:
    """PhysX event lifecycle is cached so sleeping contacts are not erased.

    API source: https://docs.omniverse.nvidia.com/dev-guide/latest/programmer_ref/physics/rb_physics.html
    No contact value is consumed by the controller or observation builder.
    """
    def __init__(self, stage, actor_names, output, *, scene_root=None):
        import carb
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema

        self.actor_names = dict(actor_names)
        self.scene_prefix = scene_root.rstrip('/') + '/' if scene_root else None
        if self.scene_prefix and any(not path.startswith(self.scene_prefix) for path in actor_names):
            raise ValueError('Tracked contact actor outside the episode scene')
        self.active = {}
        self.error = None
        self.events_seen = 0
        self.events = []
        self.stream = gzip.open(output, "xt", encoding="utf-8", compresslevel=1)
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        for path in actor_names:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                raise ValueError("Contact actor missing from stage")
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._callback)

    def _callback(self, headers, data):
        from pxr import PhysicsSchemaTools
        from omni.physx.bindings._physx import ContactEventType
        try:
            for header in headers:
                actors = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (header.actor0, header.actor1)]
                if self.scene_prefix:
                    owned = [actor.startswith(self.scene_prefix) for actor in actors]
                    if not any(owned):
                        continue
                    if not all(owned):
                        raise ValueError(f'Contact crosses episode scenes: {actors}')
                colliders = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (header.collider0, header.collider1)]
                key = tuple(sorted(zip(actors, colliders)))
                if header.type == ContactEventType.CONTACT_LOST:
                    self.active.pop(key, None)
                    self.events.append({"event": "lost", "actors": [self.actor_names.get(a, "fixture:" + a) for a in actors],
                                        "colliders": colliders, "points": []})
                elif header.type in (ContactEventType.CONTACT_FOUND, ContactEventType.CONTACT_PERSIST):
                    count, offset = header.num_contact_data, header.contact_data_offset
                    if count <= 0 or offset < 0 or offset + count > len(data):
                        raise ValueError("Contact report has missing or incomplete contact points")
                    points = []
                    touching = False
                    for index in range(offset, offset + count):
                        contact = data[index]
                        separation = float(contact.separation)
                        impulse = [float(v) for v in contact.impulse]
                        if not all(math.isfinite(v) for v in [separation, *impulse]):
                            raise ValueError("Nonfinite native contact")
                        touching |= separation <= 0 or math.hypot(*impulse) > 0
                        points.append({"separation_m": separation, "impulse_Ns": impulse,
                                       "position_world": [float(v) for v in contact.position],
                                       "normal_world": [float(v) for v in contact.normal]})
                    pair = [self.actor_names.get(a, "fixture:" + a) for a in actors]
                    if touching:
                        self.active[key] = pair
                    else:
                        self.active.pop(key, None)
                    self.events.append({"event": "found" if header.type == ContactEventType.CONTACT_FOUND else "persists",
                                        "actors": pair, "colliders": colliders,
                                        "actual_contact": touching, "points": points})
                    self.events_seen += 1
                else:
                    raise ValueError("Unknown native contact event")
        except Exception as exc:
            # Exceptions raised directly in PhysX callbacks may be swallowed by Kit.
            self.error = exc

    def current_pairs(self):
        return sorted({tuple(sorted(pair)) for pair in self.active.values()})

    def record(self, tick, *, substeps=None):
        if self.error is not None:
            raise RuntimeError("Native contact callback failed") from self.error
        if not self.events_seen:
            raise RuntimeError("Contact monitor has not observed the setup contacts")
        row = {"tick": tick, "monitor_ready": True, "pairs": self.current_pairs(), "events": list(self.events)}
        if substeps is not None:
            row["substeps"] = substeps
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.stream.flush()
        self.events.clear()
        return row

    def close(self):
        self.subscription = None
        self.stream.close()
