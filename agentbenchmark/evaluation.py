"""Offline evaluator of recorded physics state; never import into policy observations.

All numeric tolerances below are declared DEVELOPMENT defaults, not calibrated
physical thresholds. Missing/invalid traces raise errors, not task-failure scores.
"""
from dataclasses import dataclass
from collections import deque
import json
from pathlib import Path
import math
import numpy as np
from .geometry import corners, obbs, box_gap, rotation, adjacent, xy_distance


@dataclass
class Frame:
    t: float
    poses: dict  # id -> [x,y,z,w,x,y,z], tabletop-relative
    robot_boxes: list  # every collision-link AABB in the same frame; never absent


def validate_frame(scene, frame):
    if set(frame.poses) != set(scene.mapping()):
        raise ValueError("Body identity set changed")
    for body in scene.bodies:
        pose = frame.poses[body.name]
        if np.shape(pose) != (7,) or not np.isfinite(pose).all():
            raise ValueError("Invalid pose")
        rotation(pose[3:])
        if body.static:
            same_position = np.allclose(pose[:3], body.position, atol=1e-7, rtol=0)
            q = np.asarray(pose[3:])
            same_rotation = min(np.max(np.abs(q-body.q)), np.max(np.abs(q+body.q))) <= 1e-7
            if not same_position or not same_rotation:
                raise ValueError("Fixed fixture moved in trace")
    if not frame.robot_boxes:
        raise ValueError("Robot clearance evidence missing")
    for box in frame.robot_boxes:
        if (np.shape(box) != (2, 3) or not np.isfinite(box).all()
                or np.any(np.asarray(box)[0] > np.asarray(box)[1])):
            raise ValueError("Invalid robot collision box")

@dataclass
class Trace:
    frames: list[Frame]
    decision_end: float
    dt: float
    source: str  # synthetic_fixture or native_capture, retained in results
    trigger_time: float | None = None

    def validate(self, scene):
        if self.source not in ('synthetic_fixture', 'native_capture'):
            raise ValueError('Explicit trace provenance required')
        if not self.frames or not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('Nonempty positive-timestep trace required')
        times=np.array([f.t for f in self.frames])
        if not np.isfinite(times).all() or abs(times[0])>1e-8 or not np.allclose(np.diff(times),self.dt,atol=1e-7,rtol=0):
            raise ValueError('Contiguous sampled frames starting at zero required')
        if not math.isfinite(self.decision_end) or self.decision_end<0 or self.decision_end>times[-1]:
            raise ValueError('Invalid decision end')
        if not np.any(np.isclose(times,self.decision_end,atol=1e-7,rtol=0)):
            raise ValueError('Decision end must be a recorded tick')
        if self.trigger_time is not None:
            if not math.isfinite(self.trigger_time) or self.trigger_time<=self.decision_end or not np.any(np.isclose(times,self.trigger_time,atol=1e-7,rtol=0)):
                raise ValueError('Trigger must be a recorded post-decision tick')
        for frame in self.frames:
            validate_frame(scene,frame)


def load_trace(path):
    data=json.loads(Path(path).read_text())
    if data.get('schema')!='tabletop-trace-v1': raise ValueError('Unknown trace schema')
    return Trace([Frame(**f) for f in data['frames']],data['decision_end'],data['dt'],data['source'],data.get('trigger_time'))


def clear(body, frame, margin=.01):
    p=corners(body,frame.poses[body.name]);lo=p.min(0);hi=p.max(0)
    return all(np.linalg.norm(np.maximum(np.maximum(np.asarray(box)[0]-hi,lo-np.asarray(box)[1]),0))>=margin
               for box in frame.robot_boxes)


def stable(body, frames, tolerance=.002):
    p=np.array([corners(body,f.poses[body.name]) for f in frames])
    return float(np.linalg.norm(np.ptp(p,axis=0),axis=1).max()) <= tolerance


def window(trace, seconds=1., end=None):
    end=trace.frames[-1].t if end is None else end
    frames=[f for f in trace.frames if end-seconds-1e-7<=f.t<=end+1e-7]
    if not frames or frames[-1].t-frames[0].t<seconds-1e-7:
        raise ValueError('Insufficient continuous stability window')
    return frames


def connected(scene, frame, root, allowed):
    bodies=scene.mapping();seen={root};pending=[root]
    while pending:
        a=pending.pop()
        for b in sorted(set(allowed)-seen):
            if adjacent(bodies[a],frame.poses[a],bodies[b],frame.poses[b]):
                seen.add(b);pending.append(b)
    return seen


def tilted(pose, degrees=55):
    # Jenga poses use the original bottom reference and directed local +Z.
    return rotation(pose[3:])[2,2]<math.cos(math.radians(degrees))


def domino_tilted(pose, degrees=55):
    # Unmarked domino cuboids are centred at their COM: local +Z and -Z
    # describe the same upright geometry, including after an end-over-end turn.
    return abs(rotation(pose[3:])[2,2])<math.cos(math.radians(degrees))


def persistent_events(frames, names, predicate, duration):
    starts={};events={}
    for f in frames:
        for n in names:
            if predicate(n,f):
                starts.setdefault(n,f.t)
                if f.t-starts[n]>=duration-1e-8: events.setdefault(n,starts[n])
            else: starts.pop(n,None)
    return events


def _tower(scene, trace, contacts=None):
    from robotower.scoring import score, PeakHeight
    # Start with the source evaluator's geometric components, stability and clearance.
    frames=[];robots=[];peak=PeakHeight()
    for f in trace.frames:
        row={}
        for b in scene.bodies:
            if b.role!='material': continue
            if any(p.kind!='box' or tuple(p.q)!=(1,0,0,0) for p in b.parts):
                raise ValueError('Tower adapter requires original box unions')
            p=f.poses[b.name]
            row[b.name]={'boxes':[{'size':x.size,'center':x.center} for x in b.parts],
                         'position':p[:3],'orientation_wxyz':p[3:]}
        if f.t <= trace.decision_end+1e-8:
            peak.observe(row,0.,round(f.t/trace.dt))
        if f.t >= trace.decision_end-1e-8:
            frames.append(row);robots.append(f.robot_boxes)
    result=score(frames,robots,0.,trace.dt)
    lo, hi = np.asarray(scene.parameters['build_zone']['xy_bounds_m'])
    # Apply the boundary to whole connected components, so an outside support
    # cannot be discarded while retaining a taller inside member's score.
    tail = window(trace)
    bodies = scene.mapping()
    for component in result['components']:
        inside = all(np.all(corners(bodies[n], f.poses[n])[:, :2] >= lo - 1e-9)
                     and np.all(corners(bodies[n], f.poses[n])[:, :2] <= hi + 1e-9)
                     for f in tail for n in component['objects'])
        if not inside:
            component['reasons'].append('outside_build_zone')
            component['eligible'] = False
        if contacts is not None and component['eligible']:
            supported = set(component['objects']) & set(contacts['settled_contact_supported'])
            if len(supported) < len(component['objects']):
                component['without_measured_support'] = sorted(set(component['objects']) - supported)
                if supported:
                    component['height_m'] = min(
                        max(corners(bodies[n], f.poses[n])[:, 2].max() for n in supported)
                        for f in tail)
                else:
                    component['reasons'].append('no_measured_table_support')
                    component['eligible'] = False
    result['height_m'] = max((c['height_m'] for c in result['components'] if c['eligible']), default=0.)
    result['build_zone'] = scene.parameters['build_zone']
    result['protocol'] = scene.parameters['build_zone']['version']
    return {'score':result['height_m'],'unit':'m','details':result,
            'submission_height_m':result['height_m'],'peak_height_m':peak.height_m,
            'peak_physics_step':peak.physics_step}


def _cantilever(scene,trace,contacts=None):
    frames=window(trace);all_settle=[f for f in trace.frames if f.t>=trace.decision_end]
    materials=[b.name for b in scene.bodies if b.role=='material'];bodies=scene.mapping()
    root=scene.parameters['support'];groups=[connected(scene,f,root,materials) for f in frames]
    kept=set.intersection(*groups)-{root}
    if contacts is not None:
        kept &= set(contacts['settled_contact_supported'])
    # Any member in the scored support-connected structure which reaches table invalidates it.
    invalid=any(corners(bodies[n],f.poses[n])[:,2].min()<=.001 for f,g in zip(frames,groups) for n in g-{root})
    eligible=bool(kept) and not invalid
    eligible &= all(stable(bodies[n],frames) and all(clear(bodies[n],f) for f in all_settle) for n in kept)
    reach=min(max(corners(bodies[n],f.poses[n])[:,0].max() for n in kept) for f in frames) if kept else 0.
    score=max(0.,reach-scene.parameters['edge_x_m']) if eligible else 0.
    return {'score':score,'unit':'m','eligible':bool(eligible),'table_bypass':invalid,'component':sorted(kept),
            'connectivity':('continuous physical contact path and geometric proximity' if contacts is not None
                            else 'geometric proximity only')}


def _rods(scene,trace,contacts=None):
    bodies=scene.mapping();balls=[b.name for b in scene.bodies if b.role=='ball']
    rods=[b.name for b in scene.bodies if b.role=='rod']
    p=scene.parameters;frames=window(trace)
    center=np.asarray(p['container_center_xy_m'])
    lost={n for f in trace.frames for n in balls if
          f.poses[n][2]<p['loss_plane_z_m'] or
          np.linalg.norm(np.asarray(f.poses[n][:2])-center)>
          p['container_inner_radius_m']+p['loss_radial_margin_m']}
    def outside(n,f):
        return xy_distance(bodies[n],f.poses[n],center)>p['container_outer_radius_m']+.001
    extracted={n for n in rods if all(outside(n,f) for f in frames) and stable(bodies[n],frames)}
    table=bodies['table']
    half=np.asarray(table.parts[0].size[:2])/2
    on_table={n for n in extracted if all(f.poses[n][2]>=-.002 and
              np.all(np.abs(np.asarray(f.poses[n][:2])-table.position[:2])<=half) for f in frames)}
    if contacts is not None:
        on_table &= set(contacts['settled_contact_supported'])
    penetrated=set(contacts['rod_robot_penetrations']) if contacts is not None else set()
    removed=on_table-penetrated
    settle=[f for f in trace.frames if f.t>=trace.decision_end]
    eligible=all(clear(b,f) for f in settle for b in scene.bodies if not b.static)
    # Ball manipulation/contact must additionally be audited by native contact records.
    return {'score':len(removed)*(len(balls)-len(lost))/len(balls) if eligible else 0.,
            'unit':'effective_rods','removed':sorted(removed),'lost':sorted(lost),'eligible':eligible,
            'stable_outside_rods':sorted(extracted),
            'extracted_off_table':sorted(extracted-on_table),'excluded_for_penetration':sorted(extracted&penetrated),
            'contact_rule_audit':'required_separately; poses cannot establish no direct ball manipulation'}


def _rocker(scene,trace,contacts=None):
    frames=window(trace,seconds=3.);settle=[f for f in trace.frames if f.t>=trace.decision_end]
    bodies=scene.mapping();cargo=[b.name for b in scene.bodies if b.role=='material'];root='deck'
    groups=[connected(scene,f,root,cargo) for f in frames]
    kept=set.intersection(*groups)-{root}
    if contacts is not None:
        kept &= set(contacts['settled_contact_supported'])
    # Ignore global motion: goods must stop sliding relative to the swinging deck.
    def relative_stable(n):
        points=[]
        for f in frames:
            deck=f.poses[root];R=rotation(deck[3:])
            points.append((corners(bodies[n],f.poses[n])-deck[:3])@R)
        return float(np.linalg.norm(np.ptp(points,axis=0),axis=1).max())<=.002
    kept={n for n in kept if relative_stable(n) and all(corners(bodies[n],f.poses[n])[:,2].min()>.001 for f in frames)}
    # A cargo piece becomes loaded only after entering deck-connected geometry above the fall plane.
    loaded=set();lost=set()
    for f in trace.frames:
        loaded |= connected(scene,f,root,cargo)-{root}
        lost|={n for n in loaded if f.poses[n][2]<scene.parameters['fall_plane_z_m']}
    eligible=all(clear(bodies[n],f) for f in settle for n in kept|{root})
    return {'score':len(kept) if eligible else 0,'unit':'pieces','retained':sorted(kept),
            'ever_loaded':sorted(loaded),'ever_fallen':sorted(lost),'eligible':eligible,
            'contact_rule_audit':'required_separately; positions cannot prove no hand stabilization',
            'window_status':'3s development window; must be calibrated to several swing periods'}


def _domino(scene,trace,contacts=None):
    names=scene.parameters['order'];bad=set(scene.parameters['initially_fallen']);good=set(names)-bad
    cutoff=trace.trigger_time if trace.trigger_time is not None else trace.frames[-1].t
    repair=[f for f in trace.frames if f.t<cutoff-1e-8] if trace.trigger_time is not None else trace.frames
    violations=persistent_events(repair,good,lambda n,f:domino_tilted(f.poses[n]),.08)
    bodies=scene.mapping()
    end=repair[-1].t;pre=window(trace,end=end)
    repaired=all(not domino_tilted(f.poses[n],10) for n in names for f in pre)
    repaired &= all(stable(bodies[n],pre) and all(clear(bodies[n],f) for f in pre) for n in names)
    intact=scene.parameters['intact_poses']
    # Upright pieces stay in their original local neighbourhood; not a zero-contact rule.
    relocated={n for n in good if any(np.linalg.norm(np.asarray(f.poses[n][:3])-intact[n][:3])>.015 for f in repair)}
    # An unmarked tile may face either way along its original transverse axis.
    # Permit the same 15 mm neighbourhood as intact tiles and a 15 degree yaw error.
    misplaced = set()
    for name in bad:
        reference = intact[name]
        axis = rotation(reference[3:])[:2, 0]
        for frame in pre:
            pose = frame.poses[name]
            direction = rotation(pose[3:])[:2, 0]
            if (np.linalg.norm(np.subtract(pose[:3], reference[:3])) > .015
                    or abs(direction @ axis) < np.linalg.norm(direction)*math.cos(math.radians(15))):
                misplaced.add(name)
                break
    ready=bool(repaired and not violations and not relocated and not misplaced)
    propagation={};order_ok=False
    if trace.trigger_time is not None:
        after=[f for f in trace.frames if f.t>=trace.trigger_time]
        propagation=persistent_events(after,names,lambda n,f:domino_tilted(f.poses[n]),.08)
        order_ok=all(n in propagation for n in names) and all(propagation[b]>=propagation[a] for a,b in zip(names,names[1:]))
    evidence = {}
    if contacts is not None:
        prefix = 0
        previous = -math.inf
        for name, tick in zip(names, contacts['domino_contact_chain_ticks']):
            onset = propagation.get(name)
            if onset is None or onset < previous or tick*trace.dt > onset+1e-8:
                break
            prefix += 1
            previous = onset
        evidence['contact_verified_prefix'] = prefix
        order_ok = order_ok and prefix == len(names)
    return {**evidence, 'misplaced_repaired_tiles':sorted(misplaced),
            'score':int(ready and order_ok),'unit':'success','repair_ready':ready,
            'good_tiles_toppled':sorted(violations),'good_tiles_relocated':sorted(relocated),
            'propagation_count':len(propagation),'propagation_order_valid':order_ok,
            'triggered':trace.trigger_time is not None,
            'trigger_audit':'native recorder must certify physical first-tile-only trigger; poses alone cannot'}


def _jenga(scene,trace):
    # State machine: original cell -> fully clear -> stable next top slot.
    bodies=scene.mapping();names=[b.name for b in scene.bodies if b.role=='material']
    size=scene.parameters['size_m'];cx,cy=scene.parameters['center_xy_m'];gap=scene.parameters['gap_m']
    cells={n:(int(n.split('_')[1])-1,int(n.split('_')[2])-1) for n in names}
    active=None;candidate_frames=deque();rounds=[];violations=[];active_at_time={}
    illegal_move_time=None
    def target(layer,slot):
        angle=layer%2*math.pi/2;d=(slot-1)*(size[1]+gap)
        return np.array([cx-math.sin(angle)*d,cy+math.cos(angle)*d,layer*size[2]+.0001])
    for f in trace.frames:
        complete=[layer for layer in set(v[0] for v in cells.values()) if sum(v[0]==layer for v in cells.values())==3]
        highest=max(complete,default=-1)
        moved=[]
        for n,(layer,slot) in cells.items():
            p=f.poses[n];origin=target(layer,slot)
            # Require full geometric clearance from its previous occupied box, not a nudge.
            old=[*origin,*((1,0,0,0) if layer%2==0 else (math.sqrt(.5),0,0,math.sqrt(.5)))]
            if box_gap(obbs(bodies[n],p)[0],obbs(bodies[n],old)[0])>.002: moved.append(n)
        if len(moved)+int(active is not None)>1:
            illegal_move_time=f.t;violations.append('multiple_blocks_removed');break
        if moved:
            active=moved[0]
            if cells[active][0]>=highest:
                illegal_move_time=f.t;violations.append('illegal_source_layer');break
            del cells[active]
        active_at_time[f.t]=active
        if active is not None:
            top=max(v[0] for v in cells.values());used={s for l,s in cells.values() if l==top}
            if len(used)==3: top+=1;used=set()
            free=[s for s in range(3) if s not in used]
            p=f.poses[active];axis=rotation(p[3:])[:,0];expected=np.array([math.cos(top%2*math.pi/2),math.sin(top%2*math.pi/2),0])
            aligned=abs(float(axis@expected))>=math.cos(.08) and not tilted(p,8)
            slot=next((s for s in free if np.linalg.norm(np.asarray(p[:3])-target(top,s))<=.004),None)
            supported=aligned and slot is not None and active in connected(scene,f,'table',names)
            clean=supported and all(clear(bodies[n],f) for n in names)
            if aligned and slot is not None and supported and clean:
                candidate_frames.append(f)
                while len(candidate_frames)>1 and candidate_frames[1].t<=f.t-.5+1e-8:
                    candidate_frames.popleft()
                if f.t-candidate_frames[0].t>=.5-1e-8:
                    if stable(bodies[active],candidate_frames):
                        rounds.append({'body':active,'time':f.t,'layer':top,'slot':slot})
                        cells[active]=(top,slot);active=None;candidate_frames.clear()
            else: candidate_frames.clear()
        # Gross toppling of any non-active block is a persistent event, evaluated below too.
    # The manipulated block may rotate during extraction; this is not tower collapse.
    fallen=persistent_events(trace.frames,names,
                             lambda n,f:n!=active_at_time.get(f.t,active) and tilted(f.poses[n],45),.08)
    first_fall=min(fallen.values(),default=float('inf'))
    accepted=[r for r in rounds if r['time']<first_fall]
    if illegal_move_time is not None and illegal_move_time>=first_fall:
        # Blocks displaced by a terminating collapse do not constitute another extraction.
        violations.clear()
    if fallen: violations.append('tower_toppled')
    return {'score':len(accepted) if not any(v!='tower_toppled' for v in violations) else 0,
            'unit':'rounds','rounds':accepted,'violations':sorted(set(violations)),
            'collapse_tick':round(first_fall/trace.dt) if fallen else None,
            'incomplete_extraction':active,'contact_rule_audit':'native no-bracing audit required',
            'threshold_status':'development cell/tilt thresholds; native game acceptance pending'}


def _state_result(scene,trace,contact_audit):
    from .challenge_scenes import NAMES as CHALLENGES
    if scene.task in CHALLENGES:
        from .challenge_evaluation import evaluate as evaluate_challenge
        return evaluate_challenge(scene,trace,contact_audit)
    from .household_scenes import NAMES as HOUSEHOLD_NAMES
    if scene.task in HOUSEHOLD_NAMES:
        from .household_evaluation import evaluate as evaluate_household
        return evaluate_household(scene,trace,contact_audit)
    from .dynamic_evaluation import REDUCERS, evaluate as evaluate_dynamic
    if scene.task in REDUCERS:
        return evaluate_dynamic(scene,trace,contact_audit)
    trace.validate(scene)
    if trace.frames[-1].t-trace.decision_end<3.-1e-7:
        raise ValueError('At least three seconds post-decision observation required')
    if scene.task == 'domino':
        result = _domino(scene, trace, contact_audit)
    elif scene.task == 'rods':
        result = _rods(scene,trace,contact_audit)
    elif scene.task in ('tower','cantilever','rocker'):
        result={'tower':_tower,'cantilever':_cantilever,'rocker':_rocker}[scene.task](scene,trace,contact_audit)
    elif scene.task=='jenga':
        result=_jenga(scene,trace)
    else:
        raise KeyError(scene.task)
    # These reducers do NOT independently certify source integrity/contact legality.
    return {'task':scene.task,'trace_source':trace.source,'validation_level':'offline_state_evaluation',
            'native_task_accepted':False, **result}



def evaluate(scene,trace,contact_audit=None, *, curling_per_puck=True):
    result=_state_result(scene,trace,contact_audit)
    if scene.task=='curling' and contact_audit is not None and curling_per_puck:
        from .curling_rules import eligible_pucks
        valid=eligible_pucks(result['pucks'],contact_audit)
        result['eligible_pucks']=sorted(valid)
        if 'stroke_mode' in scene.parameters:
            result['stroke_mode']=scene.parameters['stroke_mode']
        for puck in result['pucks']:
            puck['ring_points']=puck['score']
            if puck['puck'] not in valid:
                puck['score']=0
        result['score']=sum(puck['score'] for puck in result['pucks'])
        result['success']=all(puck['score']>0 for puck in result['pucks'])
        if contact_audit['violations'] or contact_audit.get('missing_success_evidence'):
            result['state_only_score']=sum(puck['ring_points'] for puck in result['pucks'])
        return result
    if scene.task == 'curling' and 'stroke_mode' in scene.parameters and contact_audit is not None:
        result['stroke_mode'] = scene.parameters['stroke_mode']
        strokes = contact_audit['puck_strokes']
        for puck in result['pucks']:
            puck['ring_points'] = puck['score']
            if strokes.get(puck['puck'], 0) != 1:
                puck['score'] = 0
        result['score'] = sum(puck['score'] for puck in result['pucks'])
        result['success'] = all(puck['score'] > 0 for puck in result['pucks'])
    if contact_audit is not None:
        contact_violations=contact_audit['violations']
        if scene.task == 'catch':
            from .dynamic_evaluation import credited_green_balls
            dropped = {v['target'] for v in contact_violations if v['rule'] == 'green_ball_dropped'}
            credited = credited_green_balls(result, dropped)
            result['credited_green'] = sorted(credited)
            result['score'] = max(0, len(credited) - len(result['red_caught']))
            reds = set(scene.parameters['balls']) - set(scene.parameters['green'])
            result['red_not_recovered'] = sorted(reds - set(contact_audit['red_recovered']))
            result['success'] = result['success'] and not dropped and not result['red_not_recovered']
            contact_violations = [v for v in contact_violations if v['rule'] != 'green_ball_dropped']
        if scene.task=='jenga' and result['collapse_tick'] is not None:
            contact_violations=[v for v in contact_violations if v['tick']<=result['collapse_tick']]
        invalid=(contact_violations or contact_audit.get('missing_success_evidence')
                 or (scene.task=='domino' and not contact_audit['trigger_contact_observed']))
        if invalid:
            result.setdefault('state_only_score',result['score'])
            result['score']=0
            if scene.task == 'curling' and 'stroke_mode' in scene.parameters:
                result['state_only_score'] = sum(puck['ring_points'] for puck in result['pucks'])
                for puck in result['pucks']:
                    puck['score'] = 0
            if 'success' in result:result['success']=False
    return result
