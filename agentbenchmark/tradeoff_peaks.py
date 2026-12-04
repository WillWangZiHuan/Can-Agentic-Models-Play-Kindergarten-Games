"""Audited process maxima for the five trade-off tasks, in original task units."""
from collections import deque
import math
import numpy as np

from .geometry import corners, xy_distance

PEAK_VERSION = 'task100-v2'
VERSION = 'task100-v3'
# Existing terminal stage, process share, process stage, physical unit.
RUBRICS = {
    'tower': ('stable_height_m', 30, 'peak_independent_height', 'm'),
    'cantilever': ('stable_overhang_m', 30, 'peak_independent_overhang', 'm'),
    'jenga': ('legal_rounds', 24, 'peak_confirmed_rounds', 'rounds'),
    'rods': ('effective_rods', 24, 'peak_effective_rods', 'effective_rods'),
    'rocker': ('legal_retention', 24, 'peak_simultaneous_cargo', 'pieces'),
}

def body_bounds(body, frames):
    local = corners(body, (0., 0., 0., 1., 0., 0., 0.))
    poses = np.array([f.poses[body.name] for f in frames])
    vector = poses[:, None, 4:]
    cross = 2 * np.cross(vector, local)
    world = local + poses[:, None, 3:4] * cross + np.cross(vector, cross) + poses[:, None, :3]
    return world.min(axis=1), world.max(axis=1)

def contact_groups(pairs, names, root):
    """Separate structures sharing a tabletop; a hand on a base invalidates its stack."""
    edges = {n:set() for n in names}
    on_root, on_table, held = set(), set(), set()
    for a,b in pairs:
        for n,other in ((a,b),(b,a)):
            if n not in names:
                continue
            parts = other.split('/') if other.startswith('fixture:') else ()
            table = other == 'table' or 'Table' in parts
            if other == root or root in parts or (root == 'table' and table):
                on_root.add(n)
            if table:
                on_table.add(n)
            if other.startswith('robot:'):
                held.add(n)
            if other in names:
                edges[n].add(other)
    groups=[]
    remaining=set(on_root)
    while remaining:
        stack=[min(remaining)]
        group=set(stack)
        while stack:
            new=edges[stack.pop()]-group
            stack.extend(new)
            group.update(new)
        remaining-=group
        groups.append((frozenset(group), bool(group & held), bool(group & on_table)))
    return groups

def decision_peak(scene, trace, result, contacts, credit, rows):
    task,p=scene.task,scene.parameters
    best=dict(value=0., tick=None, start_tick=None, objects=[])
    if not credit['points']:
        return best
    last=round(trace.decision_end/trace.dt)
    first=credit['evidence']['contact']['tick']
    stop=min([last+1]+[v['tick'] for v in contacts['violations'] if 'tick' in v])
    if task=='jenga':
        rounds=[r for r in result['rounds'] if first<=round(r['time']/trace.dt)<stop]
        if rounds:
            tick=round(rounds[-1]['time']/trace.dt)
            best.update(value=len(rounds),tick=tick,start_tick=tick,objects=[r['body'] for r in rounds])
        return best
    if first>=stop:
        return best
    frames=trace.frames[:stop]
    bodies=scene.mapping()
    names={n for n,b in bodies.items() if b.role==('rod' if task=='rods' else 'material') and not b.static}
    root=p.get('support','table')
    bounds={n:body_bounds(bodies[n],frames) for n in names}
    if task=='tower':
        lo,hi=np.array(p['build_zone']['xy_bounds_m'])
        inside={n:((low[:,:2]>=lo-1e-9)&(high[:,:2]<=hi+1e-9)).all(axis=1) for n,(low,high) in bounds.items()}
    if task=='rods':
        lost=set()
        balls=[n for n,b in bodies.items() if b.role=='ball']
        center=p['container_center_xy_m']
        table=bodies['table']
        half=np.array(table.parts[0].size[:2])/2
    cache_key=None
    groups=[]
    # A rolling minimum measures what the same released structure sustained for 0.5 s.
    width=math.ceil(.5/trace.dt-1e-9)
    windows={}
    for tick,row in enumerate(rows):
        if tick>=stop:
            break
        frame=frames[tick]
        if task=='rods':
            for n in balls:
                pos=frame.poses[n]
                if pos[2]<p['loss_plane_z_m'] or math.dist(pos[:2],center)>p['container_inner_radius_m']+p['loss_radial_margin_m']:
                    lost.add(n)
        if tick<first:
            continue
        key=tuple(map(tuple,row['pairs']))
        if key!=cache_key:
            groups=contact_groups(key,names,root)
            cache_key=key
        values={}
        simultaneous=set()
        bypass=task=='cantilever' and any(table_contact or any(bounds[n][0][tick,2]<=.001 for n in group)
                                          for group,_,table_contact in groups)
        for group,held,table_contact in groups:
            if held or bypass:
                continue
            if task=='tower' and all(inside[n][tick] for n in group):
                values[group]=max(bounds[n][1][tick,2] for n in group)
            elif task=='cantilever':
                values[group]=max(0.,max(bounds[n][1][tick,0] for n in group)-p['edge_x_m'])
            elif task=='rocker' and not table_contact:
                simultaneous.update(n for n in group if bounds[n][0][tick,2]>.001)
            elif task=='rods':
                for n in group:
                    pos=frame.poses[n]
                    if (n not in contacts['rod_robot_penetrations'] and pos[2]>=-.002
                            and np.all(np.abs(np.array(pos[:2])-table.position[:2])<=half)
                            and xy_distance(bodies[n],pos,center)>p['container_outer_radius_m']+.001):
                        simultaneous.add(n)
        if simultaneous:
            value=len(simultaneous)
            if task=='rods':
                value*=1-len(lost)/len(balls)
            values[frozenset(simultaneous)]=value
        for group in windows.keys()-values.keys():
            del windows[group]
        for group,value in values.items():
            if group not in windows:
                windows[group]=(tick,deque())
            begin,queue=windows[group]
            while queue and queue[-1][1]>=value:
                queue.pop()
            queue.append((tick,value))
            while queue[0][0]<tick-width:
                queue.popleft()
            if tick-begin>=width and queue[0][1]>best['value']:
                best=dict(value=float(queue[0][1]),tick=tick,start_tick=tick-width,objects=sorted(group))
    return best

def inventory_bound(scene):
    # The sum of the pieces' diameters bounds both a vertical stack and horizontal reach.
    total=0.
    for b in scene.bodies:
        if b.role=='material' and not b.static:
            points=corners(b,(0.,0.,0.,1.,0.,0.,0.))
            total+=float(np.linalg.norm(points[:,None]-points[None,:],axis=2).max())
    return total

def open_ratio(value, reference, bound):
    if value<=reference:
        return .8*max(0.,value)/reference
    return min(1., .8+.2*(value-reference)/(bound-reference))

def apply_peak(normalized, scene, evidence):
    """Split one v1 terminal weight. A certified final outcome is itself a reached maximum."""
    task = scene.task
    scale = {'rods': scene.parameters.get('initial_rods', 1),
             'rocker': scene.parameters.get('cargo_count', 1)}.get(task, 1)
    if normalized['version']!='task100-v1':
        raise ValueError('Expected the original hundred-point breakdown')
    updated={**normalized,'version':PEAK_VERSION}
    if task not in RUBRICS:
        return updated
    name,weight,peak_name,unit=RUBRICS[task]
    bound=inventory_bound(scene) if task in ('tower','cantilever') else None
    stages=[]
    active=normalized['stages'][0]['points']>0
    for stage in normalized['stages']:
        if stage['name']!=name:
            stages.append(stage)
            continue
        terminal=scale*stage['measured']
        reference=scale*stage['reference']
        peak=max(terminal,evidence['value'])
        remainder=stage['weight']-weight
        for name_part,share,value in ((peak_name,weight,peak),(name,remainder,terminal)):
            ratio=open_ratio(value,reference,bound) if bound is not None else min(1.,value/reference)
            item=dict(name=name_part,weight=share,measured=value,reference=reference,points=share*ratio if active else 0.)
            if bound is not None:
                item.update(reference_fraction=.8,maximum_reference=bound)
            stages.append(item)
    if sum(s['weight'] for s in stages)!=100 or len(stages)!=len(normalized['stages'])+1:
        raise ValueError('Trade-off stage was missing or weights do not sum to 100')
    subtotal=sum(s['points'] for s in stages)
    completion=max(0.,100.-subtotal) if bound is None and normalized['completion_credit'] else 0.
    updated.update(stages=stages, completion_credit=completion,total=round(subtotal+completion,2),
                   peak_evidence={**evidence,'unit':unit,'terminal':terminal,'credited':peak})
    return updated

def rescale_open_tasks(normalized, scene):
    """Apply v3 length scales to the same certified peaks and terminal measurements."""
    if normalized['version'] != PEAK_VERSION:
        raise ValueError('Expected a v2 scorecard with certified peak evidence')
    updated = {**normalized, 'version': VERSION}
    if scene.task not in ('tower', 'cantilever'):
        return updated

    stages = []
    active = normalized['stages'][0]['points'] > 0
    bound = inventory_bound(scene)
    if scene.task == 'cantilever':
        # Stack equal horizontal boards at their successive balance points.
        # Adding board k permits another L/(2k) of overhang in that construction.
        count = scene.parameters['count']
        length = scene.parameters['block_size_m'][0]
        balance_reference = sum(length / (2 * k) for k in range(1, count + 1))
        if not 0 < balance_reference < bound:
            raise ValueError('Invalid cantilever scale for this board inventory')

    for stage in normalized['stages']:
        name = stage['name']
        if name in ('stable_build_in_zone', 'height_above_one_piece'):
            weight = 4 if name == 'stable_build_in_zone' else 8
            stages.append({**stage, 'weight': weight,
                           'points': stage['points'] * weight / stage['weight']})
            continue
        if name not in ('peak_independent_height', 'stable_height_m',
                        'peak_independent_overhang', 'stable_overhang_m'):
            stages.append(stage)
            continue

        weight = 30 if name.startswith('peak_') else 50
        value = stage['measured']
        if scene.task == 'tower':
            reference, reference_fraction = bound, 1.
            ratio = min(1., max(0., value / bound))
        else:
            reference, reference_fraction = balance_reference, .8
            ratio = open_ratio(value, reference, bound)
        stages.append({**stage, 'weight': weight, 'reference': reference,
                       'reference_fraction': reference_fraction, 'maximum_reference': bound,
                       'points': weight * ratio if active else 0.})

    if sum(s['weight'] for s in stages) != 100:
        raise ValueError('Open-task weights must sum to 100')
    updated.update(stages=stages, total=round(sum(s['points'] for s in stages), 2),
                   completion_credit=0.)
    return updated
