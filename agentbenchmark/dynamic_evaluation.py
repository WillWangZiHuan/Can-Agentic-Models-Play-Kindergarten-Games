"""Offline state scoring for dynamic tasks; contacts are audited separately.

Development tolerances are not claims of calibrated physical accuracy. A score
never certifies source integrity, legal contact, or autonomous policy success.
"""
import math
import numpy as np
from .geometry import rotation,corners
from .evaluation import window,stable,clear
from .dynamic_motion import target_position


def local_point(frame,reference,point):
    pose=frame.poses[reference]
    return rotation(pose[3:]).T@(np.asarray(point)-np.asarray(pose[:3]))


def sphere_in_cup(frame,ball,cup,radius,inner_radius,floor,rim):
    xyz=local_point(frame,cup,frame.poses[ball][:3])
    return bool(np.linalg.norm(xyz[:2])+radius<=inner_radius+.001
                and floor+radius-.002<=xyz[2]<=rim-radius+.002)


def reject_bin_bounds(scene):
    floor, wall_y, _, wall_x, _ = scene.mapping()['reject_bin'].parts
    radius = scene.parameters['ball_radius_m']
    x = abs(wall_x.center[0]) - wall_x.size[0]/2 - radius + .001
    y = abs(wall_y.center[1]) - wall_y.size[1]/2 - radius + .001
    bottom = floor.center[2] + floor.size[2]/2 + radius - .002
    rim = wall_y.center[2] + wall_y.size[2]/2 + .002
    return x, y, bottom, rim


def sphere_in_reject_bin(frame, ball, bounds):
    x, y, z = local_point(frame, 'reject_bin', frame.poses[ball][:3])
    half_x, half_y, bottom, rim = bounds
    return abs(x) <= half_x and abs(y) <= half_y and bottom <= z <= rim


def body_in_tray(scene,frame,name,tray,inner_xy,floor=.006):
    xyz=np.array([local_point(frame,tray,p) for p in corners(scene.mapping()[name],frame.poses[name])])
    return bool(np.all(np.abs(xyz[:,:2])<=np.asarray(inner_xy)/2+.001)
                and floor-.002<=xyz[:,2].min()<=floor+.003)


def credited_green_balls(result, dropped):
    return (set(result['green_kept']) & set(result['released'])) - dropped


def _catch(scene,trace):
    p=scene.parameters;tail=window(trace,.5);green=set(p['green']);balls=p['balls']
    def contained(f,n):return sphere_in_cup(f,n,'cup',p['ball_radius_m'],p['cup_inner_radius_m'],p['cup_floor_m'],p['cup_rim_m'])
    kept=[n for n in balls if n in green and all(contained(f,n) for f in tail)]
    red_caught=sorted({n for f in trace.frames for n in balls if n not in green and contained(f,n)})
    bounds = reject_bin_bounds(scene)
    unrecovered = sorted(n for n in set(balls)-green
                         if not any(sphere_in_reject_bin(f, n, bounds) for f in trace.frames))
    # Submission before the last release cannot silently count unseen red balls as avoided.
    released=[n for n in balls if any(f.poses[n][1]<-.15 for f in trace.frames)]
    return {'score':max(0,len(kept)-len(red_caught)),'unit':'green_balls_minus_red_errors',
            'green_kept':kept,'red_caught':red_caught,'released':released,'red_not_recovered':unrecovered,
            'success':len(kept)==len(green) and not red_caught and not unrecovered and len(released)==len(balls)}


def _train(scene,trace):
    tail=window(trace,1.);bodies=scene.mapping();items=[]
    p=scene.parameters
    destinations=[(name,'wagon_load',p['tray_inner_xy_m']) for name in p['load_cargo']]
    destinations += [(name,'unload_station',p['unload_station_inner_xy_m']) for name in p['unload_cargo']]
    for name,tray,inner in destinations:
        contained=all(body_in_tray(scene,f,name,tray,inner) and clear(bodies[name],f) for f in tail)
        relative=np.array([local_point(f,tray,f.poses[name][:3]) for f in tail])
        settled=float(np.linalg.norm(np.ptp(relative,axis=0)))<=.003
        if contained and settled:items.append(name)
    return {'score':len(items),'unit':'correct_transfers','completed':items,'success':len(items)==len(destinations),'total_cargo':len(destinations)}


def goal_crossing(parameters,previous,current):
    """Return the interpolated whole-ball crossing and whether it clears the opening."""
    radius=parameters['ball_radius_m']
    line=parameters['goal_y_m']-radius
    if not previous[1]>line>=current[1]:return None
    fraction=(previous[1]-line)/(previous[1]-current[1])
    center=np.asarray(previous[:3])+fraction*(np.asarray(current[:3])-previous[:3])
    inside=(abs(center[0])+radius<parameters['goal_halfwidth_m']
            and parameters['pitch_height_m']-.002<=center[2]-radius
            and center[2]+radius<parameters['crossbar_underside_m'])
    return float(fraction),center,bool(inside)


def returned_to_field(scene,frames):
    r=scene.parameters['ball_radius_m']
    pitch=scene.mapping()['pitch'];low_y=math.inf;retreat=False
    for f in frames:
        x,y,z=local_point(f,'pitch',f.poses['ball_00'][:3])
        # Only an actual return above the playing surface counts. A ball
        # falling under the table cannot generate a save or a phantom goal.
        if abs(x)+r>pitch.parts[0].size[0]/2 or abs(y)+r>pitch.parts[0].size[1]/2:
            continue
        if not pitch.parts[0].size[2]/2+r-.002<=z<.12:continue
        world_y=f.poses['ball_00'][1];low_y=min(low_y,world_y)
        if low_y<-.12 and world_y-low_y>=.12:retreat=True
    return retreat


def _goalkeeper(scene,trace):
    p=scene.parameters;r=p['ball_radius_m'];frames=trace.frames
    prev=scene.mapping()['ball_00'].position
    last_t=0.
    goals=[]
    for frame in frames:
        current=frame.poses['ball_00'][:3]
        crossing=goal_crossing(p,prev,current)
        if crossing and crossing[2]:goals.append(last_t+crossing[0]*(frame.t-last_t))
        prev=current;last_t=frame.t
    # Outgoing recovery is a necessary geometric condition; paddle contact must
    # also be demonstrated by the independent contact reducer before acceptance.
    retreat=returned_to_field(scene,frames)
    valid=not goals and retreat
    return {'score':int(valid),'unit':'saved_shots','goal_times':goals,
            'returned_to_field':bool(retreat),'success':bool(valid),
            'requires_contact_evidence':'paddle_ball_contact_after_launch; no prolonged trapping'}


def _curling(scene,trace):
    p=scene.parameters;tail=window(trace,1.);details=[];total=0
    for name in p['pucks']:
        b=scene.mapping()[name]
        held=any(not clear(b,f) for f in tail)
        support=all(.006<=corners(b,f.poses[name])[:,2].min()<=.011 for f in tail)
        stopped=stable(b,tail)
        distance=max(float(np.linalg.norm(np.asarray(f.poses[name][:2])-p['target_center_xy_m'])) for f in tail)
        score=next((3-i for i,r in enumerate(p['target_radii_m']) if distance<=r),0) if support and stopped and not held else 0
        total+=score;details.append({'puck':name,'distance_m':distance,'score':score,'settled':bool(stopped),'released':not held})
    return {'score':total,'unit':'points','pucks':details,'success':all(d['score']>0 for d in details),
            'requires_contact_evidence':('one contiguous hand stroke per scoring puck; no pinching or lifting'
                if p.get('stroke_mode') in ('hand','hand_only') else 'one contiguous pusher contact interval per puck; no direct hand contact')}


def ball_on_spoon(parameters,frame):
    radius=parameters['ball_radius_m']
    xyz=local_point(frame,'spoon',frame.poses['ball_00'][:3])
    return (np.linalg.norm(xyz[:2])+radius<=parameters['spoon_inner_radius_m']+.001
            and parameters['spoon_floor_m']+radius-.003<=xyz[2]<=parameters['spoon_rim_m']+radius+.003)


def _carry(scene,trace):
    p=scene.parameters;r=p['ball_radius_m'];frames=trace.frames
    def above_goal(f):
        xy=np.asarray(f.poses['ball_00'][:2])-p['finish_center_xy_m']
        return bool(np.all(np.abs(xy)+r<=np.asarray(p['finish_inner_xy_m'])/2+.001))
    # The requested task ends with the ball still in the held spoon. There is
    # no pouring stage and no exception for losing the ball over the goal.
    dropped=any(f.poses['ball_00'][2]<=r+.002 for f in frames)
    overheight=any(f.poses['ball_00'][2]>p['max_ball_height_m']+.002 for f in frames)
    left_spoon=any(not ball_on_spoon(p,f) for f in frames)
    tail=window(trace,p['goal_hold_s'])
    elevated=all(corners(scene.mapping()['spoon'],f.poses['spoon'])[:,2].min()>.01 for f in tail)
    settled=float(np.linalg.norm(np.ptp(np.array([f.poses['ball_00'][:3] for f in tail]),axis=0)))<=.003
    goal_retained=all(ball_on_spoon(p,f) and above_goal(f) for f in tail) and elevated and settled
    good=bool(goal_retained and not dropped and not overheight and not left_spoon)
    return {'score':int(good),'unit':'held_arrivals','success':good,'dropped':bool(dropped),
            'overheight':bool(overheight),'left_spoon':bool(left_spoon),'goal_retained':bool(goal_retained),
            'requires_contact_evidence':'ball contacts spoon only; spoon held at goal; no obstacle bracing'}


def _push(scene,trace,contact_audit=None):
    p=scene.parameters;b=scene.mapping()['slider']
    frames=[f for f in trace.frames if f.t<=trace.decision_end+1e-8]
    valid=[];lifted=False
    for f in frames:
        pts=corners(b,f.poses['slider']);center=target_position(scene,f.t)
        inside=bool(np.all(np.abs(pts[:,:2]-center)<=np.asarray(p['target_size_xy_m'])/2+1e-8))
        supported=.004<=pts[:,2].min()<=.009
        lifted=lifted or bool(pts[:,2].min()>.012)
        valid.append(inside and supported)
    # Count only intervals with both observed endpoints inside; never credit
    # the post-decision tail or bridge an observed exit/re-entry.
    intervals=[right.t-left.t if a and b else 0.
               for left,right,a,b in zip(frames,frames[1:],valid,valid[1:])]
    inside_seconds=float(sum(intervals))
    first_push = contact_audit['first_slider_push_tick'] if contact_audit is not None else 0
    eligible = intervals[first_push:] if first_push is not None else []
    longest=run=0.
    for seconds in eligible:
        run=run+seconds if seconds else 0.
        longest=max(longest,run)
    duration=float(trace.decision_end)
    eligible_seconds = float(sum(eligible))
    score=0. if lifted else eligible_seconds
    return {'score':score,'unit':'inside_seconds','success':None,
            'lifted':lifted,'inside_seconds':inside_seconds,
            **({'state_only_score':inside_seconds} if eligible_seconds < inside_seconds else {}),
            'decision_seconds':duration,'inside_fraction':score/duration if duration else 0.,
            'longest_inside_seconds':longest,
            'requires_contact_evidence':'push-only; no hand contact or lifting'}


REDUCERS={'catch':_catch,'train':_train,'goalkeeper':_goalkeeper,'curling':_curling,'carry':_carry,'push':_push}


def evaluate(scene,trace,contact_audit=None):
    trace.validate(scene)
    if trace.frames[-1].t-trace.decision_end<3.-1e-7:
        raise ValueError('At least three seconds of post-decision physics required')
    result = _push(scene,trace,contact_audit) if scene.task == 'push' else REDUCERS[scene.task](scene,trace)
    return {'task':scene.task,'trace_source':trace.source,'validation_level':'offline_state_evaluation',
            'native_task_accepted':False,**result}
