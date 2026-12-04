"""Reducers over continuous native contacts and table-relative physics poses."""
import math

import numpy as np

from .challenge_optics import optical_path
from .challenge_scenes import REGULATION
from .dynamic_contacts import opposing_fingers
from .evaluation import clear, stable, tilted, window
from .geometry import corners, rotation


def target(p, t):
    phase = p['phase']
    return np.array([.090*math.sin(.54*t+phase), p['screen_y'],
                     p['screen_center_z']+.045*math.sin(.77*t-phase)])


def spot(p, frame):
    return optical_path(p, frame)[2]


def angle(pose):
    axis=rotation(pose[3:])[:,2]
    return math.atan2(axis[0],axis[2])


def canonical(name, bodies):
    if name.startswith('fixture:'):
        parts=name.split('/')
        if any(s.lower()=='table' or s.lower().startswith('table_') for s in parts):
            return 'table'
        return next((s for s in parts if s in bodies),name)
    return name


def support_impulses(row, frame, receiver, supports, contacts, last):
    impulses={}
    for event in row.get('events',[]):
        actors=event['actors']
        if not event.get('actual_contact') or receiver not in actors:
            continue
        i=actors.index(receiver)
        source=actors[1-i]
        if source in supports:
            impulse=sum(point['impulse_Ns'][2] for point in event['points'])
            impulses[source]=impulses.get(source,0.)+(impulse if i==0 else -impulse)
    for source in set(last)-supports:
        del last[source]
    for source in supports:
        poses=(tuple(frame.poses[receiver]),tuple(frame.poses[source]))
        if source in impulses:
            impulse=impulses[source]
            sustained=source in last and math.isclose(impulse,last[source][1],rel_tol=.1)
            last[source]=(poses,impulse,sustained)
        elif source in last:
            old_poses,impulse,sustained=last[source]
            touching_robot=any(n.startswith('robot:') for body in (receiver,source) for n in contacts.get(body,()))
            if poses==old_poses and sustained and not touching_robot:
                # Sleeping PhysX pairs persist without a new impulse. Reuse a
                # measured load only while both bodies remain exactly at rest.
                impulses[source]=impulse
            else:
                del last[source]
    return impulses


def audit(scene,trace,rows):
    bodies=scene.mapping()
    p, task=scene.parameters,scene.task
    good_ticks=0
    violations={}
    last_support=set()
    roller_direction=math.copysign(1.,p['goal_x']-p['start_x']) if task=='rollers' else 0
    retired={}
    recycled=set()
    tail_supports=[]
    replacement_impulses=[]
    last_impulses={}
    previous_angles=None
    follower_adjusted=False
    lost=0
    contact_ticks=0
    near_ticks=0
    if task=='bins':
        from .water_tanks import WaterTanks
        water=WaterTanks(p)
        centered=WaterTanks(p)
        centered_ticks=0
        adjusted_ticks=0
        lever_adjusted=False
        minimum=water.levels.copy()
        maximum=water.levels.copy()
    count=0
    for tick,row in enumerate(rows):
        if tick>=len(trace.frames) or row['tick']!=tick or row['monitor_ready'] is not True:
            raise ValueError('Discontinuous challenge contacts')
        f=trace.frames[tick]
        contacts={}
        for pair in row['pairs']:
            if len(pair)!=2 or any(not isinstance(n,str) for n in pair):
                raise ValueError('Invalid contact pair')
            a,b=(canonical(n,bodies) for n in pair)
            contacts.setdefault(a,set()).add(b)
            contacts.setdefault(b,set()).add(a)
        def neighbors(name):
            return contacts.get(name,set())
        active=0 < f.t <= min(trace.decision_end,p.get('horizon_s',math.inf))+1e-9
        tail=f.t>=trace.frames[-1].t-1.-1e-9
        count+=1
        if task=='pedestal':
            platform=f.poses['platform']
            if tilted(platform,12) or np.linalg.norm(np.array(platform[:3])-bodies['platform'].position)>.030:
                violations.setdefault('platform_displaced_or_tilted',tick)
            local=(np.array(f.poses['cargo_0'][:3])-platform[:3])@rotation(platform[3:])
            if abs(local[0])>.115 or abs(local[1])>.057 or not .014<=local[2]<=.045:
                violations.setdefault('cargo_left_platform',tick)
            if any(n.startswith('robot:') for n in neighbors('cargo_0')):
                violations.setdefault('direct_cargo_contact',tick)
            for name in p['retained_feet']:
                if np.linalg.norm(np.subtract(f.poses[name][:3],bodies[name].position))>.008 or tilted(f.poses[name],8):
                    violations.setdefault('other_foot_moved',tick)
            grounded={'new_0'} if 'new_0' in neighbors('platform') and 'table' in neighbors('new_0') else set()
            impulses=support_impulses(row,f,'platform',grounded,contacts,last_impulses)
            if tail:
                touching=neighbors('platform')
                foot=f.poses['new_0']
                seated=({'new_0','cargo_0'}<=touching and 'table' in neighbors('new_0')
                        and foot[2]<platform[2]-.012 and not tilted(foot,6)
                        and np.linalg.norm(np.subtract(foot[:2],p['target_foot_xy_m']))<=p['slot_tolerance_m']
                        and 'old_0' not in touching and not any(n.startswith('robot:') for n in touching)
                        and all({'platform','table'}<=neighbors(n) for n in p['retained_feet'])
                        and all(clear(bodies[n],f) for n in ('new_0','old_0')))
                impulse=impulses.get('new_0',0.)
                replacement_impulses.append(impulse)
                tail_supports.append({'new_0'} if seated else set())
        elif task=='rollers':
            grounded={n for n in neighbors('crate') if n in ('roller_0','roller_1','roller_2') and bool({'table','roller_dock'} & neighbors(n))
                      and f.poses[n][2]<f.poses['crate'][2]-.015}
            impulses=support_impulses(row,f,'crate',grounded,contacts,last_impulses)
            supported={n for n,impulse in impulses.items() if impulse>0.01*trace.dt}
            for n in last_support-supported:
                if roller_direction*(f.poses[n][0]-f.poses['crate'][0])<-.025:
                    retired.setdefault(n,f.poses[n][0])
            for n in supported:
                if (n in retired and roller_direction*(f.poses[n][0]-retired[n])>=.070 and
                        roller_direction*(f.poses[n][0]-f.poses['crate'][0])>.015):
                    recycled.add(n)
                    del retired[n]
            last_support=supported
            if {'table','roller_dock','bollard'} & neighbors('crate'):
                violations.setdefault('crate_touched_table_or_obstacle',tick)
            lost=0 if supported else lost+1
            if lost*trace.dt>.04:
                violations.setdefault('crate_without_grounded_roller',tick)
        elif task=='mirror' and active:
            held=opposing_fingers({n for n in neighbors('mirror') if n.startswith('robot:')})
            hit=spot(p,f)
            contact_ticks+=int(held)
            if held and hit is not None:
                distance = np.linalg.norm(hit-target(p,f.t))
                near_ticks += int(distance <= 2*p['target_radius'])
                good_ticks += int(distance <= p['target_radius'])
        elif task=='bins' and active:
            water.step((tick-1)*trace.dt,trace.dt,angle(f.poses['splitter']))
            centered.step((tick-1)*trace.dt,trace.dt,0.)
            levels=water.levels
            minimum=np.minimum(minimum,levels)
            maximum=np.maximum(maximum,levels)
            lo,hi=p['level_band_m']
            good_ticks+=int(np.all((levels>=lo)&(levels<=hi)))
            if any(n.startswith('robot:') for n in neighbors('splitter')):
                lever_adjusted |= abs(angle(f.poses['splitter']) - angle(trace.frames[0].poses['splitter'])) >= math.radians(5)
            if lever_adjusted:
                near_ticks += int(np.any((levels>=lo)&(levels<=hi)))
                adjusted_ticks += int(np.all((levels>=lo)&(levels<=hi)))
            centered_ticks+=int(np.all((centered.levels>=lo)&(centered.levels<=hi)))
            if any(n.startswith('robot:') and any(k.startswith(('tank_','water_')) for k in neighbors(n)) for n in contacts):
                violations.setdefault('direct_tank_interference',tick)
        elif task=='pendulums':
            names=['pendulum_0','pendulum_1']
            angles=np.array([angle(f.poses[n]) for n in names])
            reference_driven='reference_amplitude_rad' in p
            touching=any(n.startswith('robot:') for n in neighbors('pendulum_1'))
            if reference_driven:
                from .dynamic_motion import reference_angle
                if abs(angles[0]-reference_angle(p,f.t))>.002:
                    violations.setdefault('reference_trajectory_mismatch',tick)
                if any(n.startswith('robot:') for n in neighbors('pendulum_0')):
                    violations.setdefault('reference_contact',tick)
                follower_adjusted |= active and touching
            if active and previous_angles is not None:
                speed=(angles-previous_angles)/trace.dt
                omega=p['natural_angular_frequencies'][1] if reference_driven else np.asarray(p['natural_angular_frequencies'])
                amp=np.hypot(angles,speed/omega)
                phase=np.arctan2(-speed/omega,angles)
                # Also require motion over the preceding quarter cycle; a held pair
                # at the turning angle cannot accrue credit while motionless.
                lag=max(0,tick-round(.12/trace.dt))
                last_angles=np.array([angle(trace.frames[lag].poses[n]) for n in names])
                moving=np.all((np.abs(speed)>.15)|(np.abs(angles-last_angles)>.025))
                if reference_driven:
                    eligible=follower_adjusted and not touching and abs(amp[0]-amp[1])<=math.radians(5)
                    near_ticks += int(follower_adjusted and not touching and moving and speed[0]*speed[1]>=0
                                      and np.all((amp>=math.radians(12))&(amp<=math.radians(34)))
                                      and abs(amp[0]-amp[1])<=math.radians(10)
                                      and math.cos(phase[0]-phase[1])>=math.cos(math.radians(45)))
                else:
                    eligible=not any(opposing_fingers(neighbors(n)) for n in names)
                good_ticks+=int(eligible and moving and speed[0]*speed[1]>=0 and
                                np.all((amp>=math.radians(12))&(amp<=math.radians(34))) and
                                math.cos(phase[0]-phase[1])>=math.cos(math.radians(22)))
            previous_angles=angles
    if count!=len(trace.frames):
        raise ValueError('Missing challenge contact frames')
    report={'frames':count,'coverage_complete':True,'violations':[{'rule':k,'tick':v} for k,v in violations.items()]}
    if task=='pedestal':
        report['new_supports']=sorted(set.intersection(*tail_supports))
        if replacement_impulses:
            reaction=sum(replacement_impulses)/(len(replacement_impulses)*trace.dt)
            report['new_foot_mean_upward_force_N']=reaction
            loaded=sum(impulse>0.01*trace.dt for impulse in replacement_impulses)
            report['new_foot_loaded_fraction']=loaded/len(replacement_impulses)
            if reaction<=0.01 or loaded<=len(replacement_impulses)/2:
                report['new_supports']=[]
    if task=='rollers':
        report['recycled']=sorted(recycled)
    if task in REGULATION:
        report['valid_seconds']=round(good_ticks*trace.dt,8)
        report['near_seconds']=round(near_ticks*trace.dt,8)
    if task=='mirror':
        report['held_seconds']=round(contact_ticks*trace.dt,8)
    if task=='bins':
        report['adjusted_valid_seconds']=round(adjusted_ticks*trace.dt,8)
        report['centered_valid_seconds']=round(centered_ticks*trace.dt,8)
        report['seconds_over_centered']=round((good_ticks-centered_ticks)*trace.dt,8)
        delta=(water.levels-p['initial_level_m'])*p['tank_width_m']*p['tank_depth_m']
        report.update(min_level_m=minimum.tolist(),max_level_m=maximum.tolist(),
                      feed_ml=(water.feed*1e6).tolist(),drained_ml=(water.drained*1e6).tolist(),
                      spilled_ml=(water.spilled*1e6).tolist(),
                      mass_residual_ml=((delta-water.feed+water.drained+water.spilled)*1e6).tolist())
    return report


def evaluate(scene,trace,contacts):
    trace.validate(scene)
    if trace.frames[-1].t-trace.decision_end < 3.-1e-7 or not contacts or not contacts['coverage_complete']:
        raise ValueError('Challenge scoring requires contacts and a three-second terminal observation')
    p=scene.parameters
    details={}
    if scene.task in REGULATION:
        score=min(1.,contacts['valid_seconds']/p['horizon_s'])
        success=score>=.70
    else:
        tail=window(trace)
        bodies=scene.mapping()
        names=['crate'] if scene.task=='rollers' else ['platform','cargo_0']
        released=all(stable(bodies[n],tail) and all(clear(bodies[n],f) for f in tail) for n in names)
        if scene.task=='pedestal':
            f=tail[-1]
            old=[n for n in bodies if n.startswith('old_')]
            out=sum(abs(f.poses[n][1]-f.poses['platform'][1])>.12 or abs(f.poses[n][0]-f.poses['platform'][0])>.14 for n in old)
            score=min(out,len(contacts['new_supports']))/len(old) if released and not contacts['violations'] else 0.
            success=score==1
        else:
            x=tail[-1].poses['crate'][0]
            progress=(x-p['start_x'])/(p['goal_x']-p['start_x'])
            pts=corners(bodies['crate'],tail[-1].poses['crate'])
            inside=np.all(np.abs(pts[:,:2]-[p['goal_x'],p['goal_y']])<=p['goal_half_size'])
            success=bool(released and inside and contacts['recycled'])
            score=1. if success else min(.99,max(0.,progress)) if released else 0.
            details=dict(route_fraction=1. if inside else float(np.clip(progress,0.,1.)),
                         whole_crate_in_goal=bool(inside),released=bool(released))
    return dict(task=scene.task,score=0. if contacts['violations'] else float(score),
                **({'state_only_score':float(score)} if contacts['violations'] else {}),success=bool(success and not contacts['violations']),
                unit='fraction',trace_source=trace.source,native_task_accepted=False,**details)
