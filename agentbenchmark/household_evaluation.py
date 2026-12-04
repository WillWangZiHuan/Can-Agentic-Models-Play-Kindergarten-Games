"""Replayable contact-driven household mechanisms and terminal evaluation.

The same reducer drives only visible dirt/damage in native execution. It never
supplies controller observations. Full contact/state evidence is required.
"""
import math
import numpy as np
from .geometry import rotation, corners
from .evaluation import window, stable, clear
from .dynamic_contacts import opposing_fingers


def local(frame,name,points):
    pose=frame.poses[name]
    return (np.asarray(points)-pose[:3])@rotation(pose[3:])


def contained(scene,frame,name,container,inner,floor,rim):
    p=local(frame,container,corners(scene.mapping()[name],frame.poses[name]))
    if container=='dustpan':
        p[:,1]-=scene.parameters.get('pan_inner_center_y_m',0.)
    return bool(np.all(np.abs(p[:,:2])<=np.asarray(inner)/2+.0005)
                and p[:,2].min()>=floor-.002 and p[:,2].max()<=rim+.001)


def actor(name):
    if name.startswith('fixture:'):
        path=name.removeprefix('fixture:').split('/')
        if 'Table' in path:return 'table'
        if 'Tabletop' in path:return path[path.index('Tabletop')+1]
    return name


class HouseholdState:
    def __init__(self,scene,dt):
        self.scene,self.dt=scene,dt;self.count=0;self.previous=None
        self.wipe_distance=np.zeros(len(scene.parameters.get('stains_xy_m',[])))
        self.staged=set();self.pan_collected=set();self.violations={};self.egg_broken=False
        self.crush_seconds=0.;self.lift_run=0.;self.longest_lift=0.;self.lifted_items=set()
        self.last_grasp={};self.last_brushed={};self.touches={}
        self.brush_pushes=None
        if scene.parameters.get('sweep_transport_protocol')=='bristle-directed-chain-v1':
            from .sweep_pushes import BrushPushes
            self.brush_pushes=BrushPushes(scene,dt)
        self.handle_contacts=set();self.wall_contacts=set();self.rim_contact_points={}
        self.contact_below_rim={}
        self.entered=set()
        self.ever_entered=set()
        self.above_mouth=set()
        self.crossing_mouth={}
        self.previous_entry_frame=None
        self.sack_interior=None
        if 'rim_nodes' in scene.parameters:
            from .kraft_bag import SackInterior
            self.sack_interior=SackInterior(scene)
        self.opened_by_hand=False
        self.ever_opened_by_hand=False
        self.previous_gap=None
        self.maximum_hand_gap=0.

    def _track_sack_entry(self,frame,rim,decision):
        """Credit a continuous passage through the open rim, with no wall penetration."""
        p=self.scene.parameters
        native_paper=p.get('entry_protocol')=='native-paper-center-through-mouth-v2'
        previous=self.previous_entry_frame
        self.previous_entry_frame=frame
        low,high=rim[:,2].min(),rim[:,2].max()
        surface=None
        sack=self.sack_interior
        if native_paper and self.entered:
            paper=sack.paper(frame)
            surface=sack.surface(frame,paper)
        for name in p['items']:
            if native_paper and name in self.entered:
                if not sack.fully_outside(surface,paper,frame,name):
                    continue
                self.entered.remove(name)
            pts=local(frame,'bag',corners(sack.bodies[name],frame.poses[name]))
            if pts[:,2].min()>high:
                self.above_mouth.add(name)
                self.entered.discard(name)
                self.crossing_mouth.pop(name,None)
                continue
            outside=np.any(pts[:,:2].min(0)>rim[:,:2].max(0)) or np.any(pts[:,:2].max(0)<rim[:,:2].min(0))
            if name in self.above_mouth:
                self.above_mouth.remove(name)
                if decision and self.opened_by_hand and not outside:
                    self.crossing_mouth[name]=False
            if outside:
                self.crossing_mouth.pop(name,None)
                if np.any(pts[:,:2].min(0)>np.array(p['bag_inner_xy_m'])/2) or np.any(pts[:,:2].max(0)<-np.array(p['bag_inner_xy_m'])/2):
                    self.entered.discard(name)
                continue
            if name not in self.crossing_mouth:continue
            if surface is None:
                paper=sack.paper(frame)
                surface=sack.surface(frame,paper)
                if not native_paper:paper=surface[:len(sack.faces)]
            lid=surface[len(sack.faces):len(sack.faces)+len(sack.rim)]
            if not decision or sack.intersects(paper,frame,name):
                del self.crossing_mouth[name]
                continue
            if native_paper and not self.crossing_mouth[name] and previous is not None:
                self.crossing_mouth[name]=sack.mouth_crossed(previous,frame,name,lid)
            if pts[:,2].max()<low:
                if self.crossing_mouth.pop(name) and sack.contains(surface,frame,name):
                    self.entered.add(name)
                    self.ever_entered.add(name)
            elif not native_paper and sack.intersects(lid,frame,name):
                self.crossing_mouth[name]=True

    def _clear_of_cargo(self, frame, rim):
        """The side of a rim-gripping fingertip may brush empty paper above the load."""
        if not self.contact_below_rim:
            return True
        touching_rim = {finger.rsplit('/',1)[0] for finger,_,_ in self.rim_contact_points
                        if finger.endswith(('/link7','/link8'))}
        lowest = math.inf
        for (finger,_,_), (panel, points) in self.contact_below_rim.items():
            if (not finger.endswith(('/link7','/link8')) or finger.rsplit('/',1)[0] not in touching_rim
                    or panel not in self.sack_interior.grip_edges or not len(points)):
                return False
            pose = frame.poses[panel]
            world = points @ rotation(pose[3:]).T + pose[:3]
            lowest = min(lowest, local(frame,'bag',world)[:,2].min())
        half = np.asarray(self.scene.parameters['bag_inner_xy_m'])/2
        lo = np.minimum(rim[:,:2].min(axis=0), -half)
        hi = np.maximum(rim[:,:2].max(axis=0), half)
        for name in self.scene.parameters['items']:
            pts = local(frame,'bag',corners(self.sack_interior.bodies[name],frame.poses[name]))
            overlaps = np.all(pts[:,:2].max(axis=0)>=lo) and np.all(pts[:,:2].min(axis=0)<=hi)
            if overlaps and pts[:,2].max() >= lowest:
                return False
        return True

    def update(self,frame,row,decision=True):
        if row['tick']!=self.count or row['monitor_ready'] is not True:
            raise ValueError('Incomplete household contact coverage')
        pairs=set()
        for pair in row['pairs']:
            if len(pair)!=2 or not all(isinstance(n,str) for n in pair):raise ValueError('Invalid contact pair')
            pairs.add(tuple(sorted(actor(n) for n in pair)))
        for pair in pairs:self.touches[pair]=self.touches.get(pair,0)+1
        def touching(a,b):return tuple(sorted((a,b))) in pairs
        def violation(rule,target):self.violations.setdefault((rule,target),{'tick':self.count,'rule':rule,'target':target})
        for event in row.get('events',[]):
            names=[actor(n) for n in event['actors']]
            paper=next((i for i,n in enumerate(names) if n=='bag' or n.startswith('paper_')),None)
            if paper is None:continue
            name=names[paper];finger=names[1-paper]
            if not finger.startswith('robot:'):continue
            collider=event['colliders'][paper];key=(finger,collider,event['colliders'][1-paper])
            self.handle_contacts.discard(key);self.wall_contacts.discard(key)
            self.rim_contact_points.pop(key,None)
            self.contact_below_rim.pop(key,None)
            if event['event']=='lost' or not event.get('actual_contact'):continue
            if 'rim_edges' in self.scene.parameters:
                edge=self.sack_interior.grip_edges.get(name)
                is_grip=False
                positions=np.asarray([point['position_world'] for point in event.get('points',[])],dtype=float).reshape(-1,3)
                pts=local(frame,name,positions-(0.,0.,.765))
                near=np.zeros(len(pts),dtype=bool)
                if edge is not None and len(pts):
                    closest=edge[0]
                    if len(edge)==2:
                        ab=edge[1]-edge[0]
                        closest=edge[0]+np.clip((pts-edge[0])@ab/(ab@ab),0,1)[:,None]*ab
                    near=np.linalg.norm(pts-closest,axis=1)<=.018
                    is_grip=bool(near.any())
                    if is_grip:self.rim_contact_points[key]=positions[near]
                if not len(pts) or not finger.endswith(('/link7','/link8')) or not near.all():
                    self.contact_below_rim[key]=(name,pts[~near])
            else:
                is_grip='/bag/shape_' in collider and int(collider.rsplit('_',1)[1])>=5
            (self.handle_contacts if is_grip else self.wall_contacts).add(key)
        for name in ('cloth','brush','dustpan','bag'):
            fingers={n for pair in pairs if name in pair for n in pair if n.startswith('robot:')}
            if name=='bag':fingers={key[0] for key in self.handle_contacts}
            if name=='bag' and 'rim_edges' in self.scene.parameters:
                # Two widely separated fingers resting on opposite walls do not pinch a paper edge.
                pinch=any(np.min(np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1))<=.012
                          for (left,*_),a in self.rim_contact_points.items() if left.endswith('/link7')
                          for (right,*_),b in self.rim_contact_points.items() if right==left[:-1]+'8')
                if not pinch:continue
            if opposing_fingers(fingers):self.last_grasp[name]=self.count
        def held(name):return (self.count-self.last_grasp.get(name,-100000))*self.dt<=.04+1e-9
        p=self.scene.parameters
        if self.scene.task=='wipe':
            for name in p['items']:
                if contained(self.scene,frame,name,'staging_tray',p['staging_inner_xy_m'],.003,.12) and touching(name,'staging_tray'):
                    self.staged.add(name)
                if corners(self.scene.mapping()[name],frame.poses[name])[:,2].min()<-.025:violation('dinnerware_dropped',name)
            if decision and self.previous is not None and held('cloth') and touching('cloth','table'):
                pose=frame.poses['cloth'];R=rotation(pose[3:])
                distance=float(np.linalg.norm(np.asarray(pose[:2])-self.previous.poses['cloth'][:2]))
                # Require a flat bottom close to the actual table, not a raised rag
                # touching a plate or the thin edge of an upright rag.
                bottom=pose[2]-.009*R[2,2]
                if R[2,2]>.95 and -.002<=bottom<=.003 and 0<distance<=.01:
                    xy=np.array([[*s,.0002] for s in p['stains_xy_m']])
                    q=local(frame,'cloth',xy)
                    covered=np.all(np.abs(q[:,:2])+p['stain_radius_m']<=np.asarray(p['cloth_half_xy_m']),axis=1)
                    self.wipe_distance[covered]+=distance
        elif self.scene.task=='grocery':
            force=0.;impact=0.
            top=corners(self.scene.mapping()['eggs'],frame.poses['eggs'])[:,2].max()
            for event in row.get('events',[]):
                if not event.get('actual_contact') or 'eggs' not in [actor(n) for n in event['actors']]:continue
                for point in event['points']:
                    impulse=float(np.linalg.norm(point['impulse_Ns']));impact+=impulse
                    if point['position_world'][2]-.765>=top-.004 and abs(point['normal_world'][2])>.5:
                        force+=impulse/self.dt
            self.crush_seconds=self.crush_seconds+self.dt if force>p['egg_crush_force_N'] else 0.
            if self.crush_seconds>=p['egg_crush_duration_s']-1e-8 or impact>p['egg_impact_Ns']:
                self.egg_broken=True
            bagpose=frame.poses['bag'];R=rotation(bagpose[3:])
            bottom=corners(self.scene.mapping()['bag'],bagpose)[:,2].min()
            lifted=bottom>=p['lift_height_m'] and R[2,2]>=math.cos(math.radians(p['maximum_tilt_degrees'])) and held('bag')
            no_hands=not any(n.startswith('robot:') and other in p['items'] for pair in pairs for n,other in (pair,pair[::-1]))
            if 'rim_nodes' in p:
                from .kraft_bag import mouth,opening_depth
                rim=mouth(self.scene,frame)
                gap=opening_depth(rim,p["bag_inner_xy_m"][0])
                hand=any(n.startswith('robot:') and n.endswith(('/link7','/link8'))
                         and other.startswith('paper_') for pair in pairs for n,other in (pair,pair[::-1]))
                if decision and hand:self.maximum_hand_gap=max(self.maximum_hand_gap,gap)
                minimum_gap=p['minimum_open_gap_m']
                if gap<minimum_gap:
                    self.opened_by_hand=False
                elif decision and hand and self.previous_gap is not None:
                    if p.get('opening_protocol')=='finger-crosses-closed-rim-threshold-v1':
                        opened=self.previous_gap<minimum_gap
                    else:
                        opened=gap>self.previous_gap+.000003
                    if opened:
                        self.opened_by_hand=True
                        self.ever_opened_by_hand=True
                self.previous_gap=gap
                self._track_sack_entry(frame,rim,decision)
                if p.get('lift_contact_protocol')=='pinched-rim-clear-of-cargo-v2':
                    if lifted and no_hands:no_hands=self._clear_of_cargo(frame,rim)
                else:
                    no_hands=no_hands and not self.wall_contacts
            if lifted and no_hands:
                if self.sack_interior is None:
                    current={n for n in p['items'] if contained(self.scene,frame,n,'bag',p['bag_inner_xy_m'],p['bag_floor_m'],p['bag_rim_m'])}
                else:
                    candidates=self.entered if not self.lift_run else self.entered & self.lifted_items
                    current=set()
                    if candidates:
                        surface=self.sack_interior.surface(frame)
                        current={n for n in candidates if self.sack_interior.contains(surface,frame,n)}
                self.lift_run+=self.dt
                if self.lift_run<=self.dt+1e-9:self.lifted_items=current
                else:self.lifted_items &= current
                self.longest_lift=max(self.longest_lift,self.lift_run)
            else:self.lift_run=0.;self.lifted_items=set()
        elif self.scene.task=='sweep':
            for pair in pairs:
                for a,b in (pair,pair[::-1]):
                    if a.startswith('robot:') and b in p['debris']:violation('direct_debris_hand_contact',b)
                    if a.startswith('robot:') and b=='bin':violation('bin_interference','bin')
            pan_held=held('dustpan')
            if self.brush_pushes is not None:
                neighbors={}
                for a,b in pairs:
                    neighbors.setdefault(a,set()).add(b);neighbors.setdefault(b,set()).add(a)
                now_held=opposing_fingers({n for n in neighbors.get('brush',()) if n.startswith('robot:')})
                brush_held=held('brush')
                if self.brush_pushes.grips is not None:
                    now_held,brush_held,pan_held=self.brush_pushes.grips.update(row,neighbors)
                self.last_brushed=dict.fromkeys(self.brush_pushes.update(frame,row,neighbors,now_held,pan_held),self.count)
            if self.brush_pushes is not None and self.brush_pushes.pan_load is not None:
                loaded,_=self.brush_pushes.pan_load.update(frame,row,neighbors,self.last_brushed,brush_held,pan_held)
                self.pan_collected.update(loaded)
            else:
                for name in p['debris']:
                    if self.brush_pushes is None and touching('brush',name) and held('brush'):self.last_brushed[name]=self.count
                    if (name in self.last_brushed and pan_held and touching(name,'dustpan')
                        and contained(self.scene,frame,name,'dustpan',p['pan_inner_xy_m'],p['pan_floor_m'],p.get('pan_rim_m',.04))):
                        self.pan_collected.add(name)
        self.previous=frame;self.count+=1

    def report(self):
        p=self.scene.parameters
        return {'coverage_complete':True,'frames':self.count,'violations':list(self.violations.values()),
            'missing_success_evidence':[],
            'cleaned_cells':[int(i) for i,v in enumerate(self.wipe_distance) if v>=p.get('wipe_distance_m',1.)],
            'staged_items':sorted(self.staged),'pan_collected':sorted(self.pan_collected),
            **({'brush_push_evidence':self.brush_pushes.evidence} if self.brush_pushes is not None else {}),
            **({'pan_stack_evidence':self.brush_pushes.pan_load.stack_evidence}
               if self.brush_pushes is not None and self.brush_pushes.pan_load is not None else {}),
            **({'entered_through_open_mouth':sorted(self.entered),'maximum_finger_contact_gap_m':self.maximum_hand_gap,
                'ever_entered_through_open_mouth':sorted(self.ever_entered),'hand_opened':self.ever_opened_by_hand,
                'entry_protocol':p.get('entry_protocol','welded-paper-overlap-v1')}
               if 'rim_nodes' in self.scene.parameters else {}),
            'egg_broken':self.egg_broken,'final_lift_seconds':self.lift_run,
            'longest_lift_seconds':self.longest_lift,'lifted_items':sorted(self.lifted_items),
            'contact_pair_ticks':{'|'.join(k):v for k,v in sorted(self.touches.items())},
            'rule_status':'development; contact/material thresholds require calibration'}


def update_contact_record(state,frame,row,decision,substeps):
    """Replay the actual inner samples while preserving the recorded 4 ms outer clock."""
    if substeps==1 or row['tick']==0:
        state.update(frame,row,decision=decision)
        return
    from .evaluation import Frame
    samples=row.get('substeps',[])
    if row['monitor_ready'] is not True or len(samples)!=substeps:
        raise ValueError('Missing physics substeps in household contacts')
    end=0
    for i,sample in enumerate(samples):
        tick=(row['tick']-1)*substeps+i+1
        start,end=end,sample['event_end']
        if abs(sample['time_s']-tick*state.dt)>1e-9 or not start<=end<=len(row['events']):
            raise ValueError('Household inner contact clock or event offsets disagree')
        if i==substeps-1:
            if end!=len(row['events']) or sample['pairs']!=row['pairs']:
                raise ValueError('Final inner contact state differs from the control tick')
            observed=frame
        else:
            if sample['poses'].keys()!=frame.poses.keys():
                raise ValueError('Incomplete inner household pose capture')
            observed=Frame(sample['time_s'],sample['poses'],[])
        state.update(observed,{'tick':tick,'monitor_ready':True,'pairs':sample['pairs'],
                               'events':row['events'][start:end]},decision=decision)


def timed_report(state,substeps):
    result=state.report()
    if substeps>1:
        result['physics_samples']=state.count
        result['physics_step_s']=state.dt
        result['elapsed_physics_s']=(state.count-1)*state.dt
        result['frames']=1+(state.count-1)//substeps
    return result


def audit(scene,trace,rows):
    substeps=scene.parameters.get('physics_substeps_per_control_tick',1) if getattr(trace,'source',None)=='native_capture' else 1
    state=HouseholdState(scene,trace.dt/substeps)
    def recorded():
        for i,row in enumerate(rows):
            if i>=len(trace.frames):raise ValueError('Too many contact frames')
            update_contact_record(state,trace.frames[i],row,trace.frames[i].t<=trace.decision_end+1e-9,substeps)
            yield row
    delivered=None
    if state.brush_pushes is not None:
        delivered=sweep_transfers(scene,trace,recorded())
    else:
        for _ in recorded():pass
    if state.count!=1+(len(trace.frames)-1)*substeps:raise ValueError('Missing contact frames')
    result=timed_report(state,substeps)
    if delivered is not None:result['pan_transferred_to_bin']=sorted(delivered)
    return result


def sweep_transfers(scene, trace, rows):
    """Replay held-pan custody through discharge and verify the terminal bin state."""
    p = scene.parameters
    debris = set(p['debris'])
    brushed, carried, delivered = set(), set(), set()
    last_grip = {}
    count = 0
    from .sweep_pushes import BrushPushes
    pushes = BrushPushes(scene, trace.dt) if p.get('sweep_transport_protocol')=='bristle-directed-chain-v1' else None
    allowed = debris | {'dustpan', 'bin'}
    for tick, row in enumerate(rows):
        if tick >= len(trace.frames) or row['tick'] != tick or row['monitor_ready'] is not True:
            raise ValueError('Discontinuous sweep transfer evidence')
        frame = trace.frames[tick]
        count += 1
        neighbors = {}
        for left, right in row['pairs']:
            left, right = actor(left), actor(right)
            neighbors.setdefault(left, set()).add(right)
            neighbors.setdefault(right, set()).add(left)
        for tool in ('brush', 'dustpan'):
            if opposing_fingers({n for n in neighbors.get(tool, ()) if n.startswith('robot:')}):
                last_grip[tool] = tick
        def held(tool):
            return tool in last_grip and (tick - last_grip[tool]) * trace.dt <= .04 + 1e-9

        brush_held,pan_held=held('brush'),held('dustpan')
        if pushes is not None:
            can_stroke=opposing_fingers({n for n in neighbors.get('brush',()) if n.startswith('robot:')})
            if pushes.grips is not None:
                can_stroke,brush_held,pan_held=pushes.grips.update(row,neighbors)
            brushed=pushes.update(frame,row,neighbors,can_stroke,pan_held)

        if pushes is not None and pushes.pan_load is not None:
            loaded,lost=pushes.pan_load.update(frame,row,neighbors,brushed,brush_held,pan_held)
            carried=pushes.pan_load.carried
            delivered.difference_update(loaded | lost)
        else:
            # Falling onto a pile on the table also interrupts a transfer.
            pending = [n for n in debris if any(a == 'table' or a.startswith('fixture:')
                                               for a in neighbors.get(n, ()))]
            grounded = set(pending)
            while pending:
                adjacent = (neighbors[pending.pop()] & debris) - grounded
                grounded.update(adjacent)
                pending.extend(adjacent)
            for name in debris:
                near = neighbors.get(name, set())
                brushing = 'brush' in near and brush_held
                if brushing and pushes is None:
                    brushed.add(name)
                # Bristle motion establishes a pickup. A crumb already supported in
                # the held pan keeps that custody when the held brush comes to rest.
                pickup_or_custody = name in brushed or (pushes is not None and name in carried)
                in_held_pan = (pickup_or_custody and 'dustpan' in near and pan_held and
                               contained(scene, frame, name, 'dustpan', p['pan_inner_xy_m'], p['pan_floor_m'], p.get('pan_rim_m', .04)))
                permitted_support = (pushes is None or (name not in grounded and ('brush' not in near or brushing)))
                if in_held_pan and permitted_support and not near - allowed - {'brush'}:
                    carried.add(name)
                    delivered.discard(name)
                elif name in carried and (name in grounded or near - allowed or ('dustpan' in near and not pan_held)):
                    # A spill or direct push breaks custody. A subsequent brush may
                    # start a fresh pickup, but cannot complete a disposal by itself.
                    carried.remove(name)
                    delivered.discard(name)
                    if not brushing:
                        brushed.discard(name)

        # A pile can support the new crumb without direct contact with the bin.
        # Only contained crumbs connected to the bin can establish that landing.
        bin_load = set()
        pending = list(neighbors.get('bin', set()) & debris)
        while pending:
            name = pending.pop()
            if name in bin_load or not contained(scene, frame, name, 'bin', p['bin_inner_xy_m'],
                                                 p['bin_floor_m'], p['bin_rim_m']):
                continue
            bin_load.add(name)
            pending.extend((neighbors[name] & debris) - bin_load)
        delivered.update(n for n in carried & bin_load if 'dustpan' not in neighbors[n])

    if count != len(trace.frames):
        raise ValueError('Missing sweep transfer evidence')
    tail = window(trace)
    bodies = scene.mapping()
    return {n for n in delivered if stable(bodies[n], tail)
            and all(contained(scene, f, n, 'bin', p['bin_inner_xy_m'], p['bin_floor_m'], p['bin_rim_m'])
                    and clear(bodies[n], f) for f in tail)}


def evaluate(scene,trace,contacts):
    if contacts is None:raise ValueError('Household scoring requires contact evidence')
    trace.validate(scene)
    if trace.frames[-1].t-trace.decision_end<3.-1e-7:raise ValueError('Three-second terminal observation required')
    tail=window(trace,1.);p=scene.parameters
    if scene.task=='wipe':
        restored=[]
        for n in p['items']:
            desired=p['restore_poses'][n];b=scene.mapping()[n]
            def oriented(pose):
                if n in p['restore_yaw_free_items']:
                    return float(rotation(pose[3:])[:,2]@rotation(desired[3:])[:,2])>=math.cos(math.radians(p['restore_angle_degrees']))
                return abs(np.dot(pose[3:],desired[3:]))>=math.cos(math.radians(p['restore_angle_degrees'])/2)
            ok=all(np.linalg.norm(np.asarray(f.poses[n][:3])-desired[:3])<=p['restore_position_tolerance_m']
                and oriented(f.poses[n])
                and clear(b,f) for f in tail)
            if ok and n in contacts['staged_items'] and stable(b,tail):restored.append(n)
        clean=len(contacts['cleaned_cells'])/len(p['stains_xy_m']);fraction=len(restored)/len(p['items'])
        cloth_released=all(clear(scene.mapping()['cloth'],f) for f in tail)
        result={'score':clean*fraction if cloth_released else 0.,
                'unit':'clean_and_restored_fraction','clean_fraction':clean,
                'restored':restored,'cloth_released':cloth_released,
                'success':cloth_released and clean>=.97 and len(restored)==len(p['items'])}
    elif scene.task=='grocery':
        lift=contacts['final_lift_seconds']>=p['lift_hold_s']
        items=[n for n in contacts['lifted_items'] if (n!='eggs' or not contacts['egg_broken'])
               and stable_relative(trace,n,'bag')]
        result={'score':len(items) if lift else 0,'unit':'intact_lifted_items','packed':items if lift else [],
                'egg_broken':contacts['egg_broken'],'lift_verified':lift,'success':lift and len(items)==len(p['items'])}
    else:
        eligible=contacts['pan_collected']
        if p.get('sweep_transport_protocol')=='bristle-directed-chain-v1':
            if 'pan_transferred_to_bin' not in contacts:raise ValueError('Missing held-pan discharge evidence')
            eligible=contacts['pan_transferred_to_bin']
        collected=[n for n in p['debris'] if n in eligible and
            all(contained(scene,f,n,'bin',p['bin_inner_xy_m'],p['bin_floor_m'],p['bin_rim_m']) and clear(scene.mapping()[n],f) for f in tail)
            and stable(scene.mapping()[n],tail)]
        result={'score':len(collected),'unit':'disposed_crumbs','disposed':collected,
                'total':len(p['debris']),'success':len(collected)==len(p['debris'])}
    if contacts['violations']:result.update(score=0,success=False)
    return {'task':scene.task,'trace_source':trace.source,'validation_level':'offline_contact_and_state_evaluation',
            'native_task_accepted':False,**result}


def stable_relative(trace,name,reference):
    positions=np.array([local(f,reference,f.poses[name][:3]) for f in window(trace,1.)])
    return bool(np.linalg.norm(np.ptp(positions,axis=0))<=.006)
