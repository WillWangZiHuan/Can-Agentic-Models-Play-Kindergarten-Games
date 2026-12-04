"""Support inside a hand-held dustpan, including a load of stacked crumbs."""


class PanLoad:
    def __init__(self, scene, dt, masses):
        self.scene = scene
        self.dt = dt
        self.masses = masses
        self.debris = set(masses)
        self.carried = set()
        self.stack_evidence = {}

    def connected(self, neighbors, seeds):
        connected = set(seeds)
        pending = list(connected)
        while pending:
            adjacent = (neighbors[pending.pop()] & self.debris) - connected
            connected.update(adjacent)
            pending.extend(adjacent)
        return connected

    def support_edges(self, row, inside):
        """Sum upward impulses on each upper crumb from the pan and lower crumbs."""
        parts = inside | {'dustpan'}
        edges = {}
        for event in row.get('events', ()):
            a, b = event['actors']
            if a not in parts or b not in parts or not event.get('actual_contact'):
                continue
            # PhysX reports the impulse on the first actor. Lateral contacts
            # cannot establish that one crumb is bearing another's weight.
            impulse = sum(point['impulse_Ns'][2] for point in event['points'])
            key = (b, a) if impulse > 0 else (a, b)
            edges[key] = edges.get(key, 0.) + abs(impulse)
        return edges

    def update(self, frame, row, neighbors, brushed, brush_held, pan_held):
        from .household_evaluation import contained

        params = self.scene.parameters
        grounded = self.connected(neighbors, (n for n in self.debris if any(
            a == 'table' or a.startswith('fixture:') for a in neighbors.get(n, ()))))
        in_contact_with_bin = self.connected(neighbors, neighbors.get('bin', set()) & self.debris)
        previous = self.carried.copy()
        candidates = (set(brushed) | self.carried) - grounded - in_contact_with_bin if pan_held else set()
        allowed = self.debris | {'dustpan', 'bin'}
        allowed_pickup = self.debris | {'dustpan'} | ({'brush'} if brush_held else set())
        inside = {n for n in candidates if neighbors.get(n)
                  and not neighbors[n] - allowed_pickup
                  and contained(self.scene, frame, n, 'dustpan', params['pan_inner_xy_m'],
                                params['pan_floor_m'], params['pan_rim_m'])}
        loaded = {n for n in inside if 'dustpan' in neighbors[n]}
        if inside - loaded and loaded:
            edges = self.support_edges(row, inside)
            # The bottom layer of a stack must bear weight on the pan. Multiple
            # lower crumbs can share the upper particle's measured load.
            bearing = {n for n in loaded if edges.get(('dustpan',n),0.) >= .10*self.masses[n]*9.81*self.dt}
            while bearing:
                added = set()
                for name in inside - bearing:
                    support = {lower:edges[lower,name] for lower in bearing if (lower,name) in edges and edges[lower,name]>0}
                    upward = sum(support.values())
                    if upward < .10*self.masses[name]*9.81*self.dt:
                        continue
                    added.add(name)
                    if name not in loaded and name not in previous:
                        self.stack_evidence.setdefault(name, dict(tick=row['tick'], lower=sorted(support),
                                                                  upward_impulse_Ns=upward))
                if not added:
                    break
                bearing.update(added)
                loaded.update(added)
        self.carried.update(loaded)
        for n in previous - loaded:
            near = neighbors.get(n, set())
            if n in grounded or near - allowed or ('dustpan' in near and not pan_held):
                self.carried.discard(n)
        return loaded, previous - self.carried
