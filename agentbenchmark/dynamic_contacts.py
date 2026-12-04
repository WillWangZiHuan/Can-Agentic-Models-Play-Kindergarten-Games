"""Task-specific rules over continuous native contact evidence, never policy input."""


def audit(scene,rows,trace,*,start_tick=0):
    frame_count=len(trace.frames);decision_tick=round(trace.decision_end/trace.dt);dt=trace.dt
    bodies=scene.mapping();violations=[];count=0;touches={};last_puck={};strokes={};paddle_run=0
    hand_curling = scene.task == 'curling' and scene.parameters.get('stroke_mode') in ('hand','hand_only')
    unheld_tool_pucks = set()
    first_slider_push = None
    last_grasp={};carry_goal_held=True;first_save_contact=None
    frame_contact_ticks=0
    red_recovered = set()
    lift_starts, lifted_cargo = {}, set()
    carry_approach = 0.
    carry_intact = True
    if scene.task == 'catch':
        from .dynamic_evaluation import reject_bin_bounds, sphere_in_reject_bin
        red = set(scene.parameters['balls']) - set(scene.parameters['green'])
        reject_bounds = reject_bin_bounds(scene)
    if scene.task == 'carry':
        from math import dist
        from .dynamic_evaluation import ball_on_spoon, local_point
        rest_half_x, rest_half_y = (s/2 for s in bodies['spoon_rest'].parts[0].size[:2])
        goal = scene.parameters['finish_center_xy_m']
        initial_distance = dist(trace.frames[0].poses['ball_00'][:2], goal)
    def violation(tick,rule,target):
        # Retain the first occurrence per rule/target; full contacts stay on disk.
        if not any(v['rule']==rule and v['target']==target for v in violations):
            violations.append({'tick':tick,'rule':rule,'target':target})
    def actor_name(name):
        if not isinstance(name,str):raise ValueError('Invalid actor identity')
        if not name.startswith('fixture:'):return name
        parts=name.removeprefix('fixture:').split('/')
        if 'Table' in parts:return 'table'
        for part in parts:
            if part in bodies:return part
        return name
    for row in rows:
        if count>=frame_count or row['tick']!=count or row['monitor_ready'] is not True:
            raise ValueError('Incomplete dynamic contact coverage')
        pairs={tuple(sorted(actor_name(n) for n in pair)) for pair in row['pairs']}
        if any(len(pair)!=2 or not all(isinstance(n,str) for n in pair) for pair in pairs):
            raise ValueError('Invalid contact pair')
        if scene.task == 'train' and count <= decision_tick:
            hands = {}
            for pair in pairs:
                for name, finger in (pair, pair[::-1]):
                    if name in bodies and bodies[name].role == 'cargo' and finger.startswith('robot:'):
                        arm, _, link = finger.rpartition('/')
                        hands.setdefault((name, arm), set()).add(link)
            heights = {key: trace.frames[count].poses[key[0]][2] for key, links in hands.items()
                       if {'link7', 'link8'} <= links}
            lift_starts = {key: lift_starts.get(key, z) for key, z in heights.items()}
            lifted_cargo.update(name for (name, arm), z in heights.items() if z-lift_starts[name, arm] >= .020)
        for name,body in bodies.items():
            if body.role!='tool':continue
            fingers={n for pair in pairs if name in pair for n in pair if n.startswith('robot:')}
            if opposing_fingers(fingers):
                if name == 'pusher' and (scene.task == 'push' or 'stroke_mode' in scene.parameters):
                    from .curling_rules import pusher_gripped
                    if not pusher_gripped(row):
                        continue
                last_grasp[name]=count
        if scene.task=='carry' and trace.frames[count].t>=trace.frames[-1].t-scene.parameters['goal_hold_s']-1e-9:
            if (count-last_grasp.get('spoon',-1000000))*dt>.04+1e-9:carry_goal_held=False
        if scene.task == 'carry':
            frame = trace.frames[count]
            x, y, _ = local_point(frame, 'spoon_rest', frame.poses['spoon'][:3])
            away_from_start = abs(x) > rest_half_x or abs(y) > rest_half_y
            if away_from_start and (count-last_grasp.get('spoon',-1000000))*dt > .04+1e-9:
                violation(count,'spoon_not_held_in_transit','spoon')
        curling_contacts = set()
        for pair in pairs:
            touches[pair]=touches.get(pair,0)+1
            for actor,target in (pair,pair[::-1]):
                robot=actor.startswith('robot:')
                tool=actor in bodies and bodies[actor].role=='tool'
                if target not in bodies:continue
                role=bodies[target].role
                if tool and role in ('projectile','puck','slider') and scene.task!='carry':
                    if (count-last_grasp.get(actor,-1000000))*dt>.04+1e-9:
                        violation(count,'tool_not_held_during_interaction',actor)
                        if scene.task=='curling' and role=='puck':
                            unheld_tool_pucks.add(target)
                hand_stroke = hand_curling and robot and actor.rsplit('/',1)[-1] in ('link6','link7','link8')
                if robot and role in ('projectile','puck','slider') and not hand_stroke:
                    violation(count,'direct_hand_contact',target)
                if scene.task=='train' and (robot or tool) and (target in scene.parameters['kinematic'] or target.startswith(('tie_','rail_'))):
                    violation(count,'interfered_with_train',target)
                if scene.task == 'catch' and target == 'reject_bin' and actor in red and actor not in red_recovered:
                    if start_tick is not None and count >= start_tick:
                        if sphere_in_reject_bin(trace.frames[count], actor, reject_bounds):
                            red_recovered.add(actor)
                if scene.task=='catch' and actor in scene.parameters['green'] and target in ('table','reject_bin'):
                    violation(count,'green_ball_dropped',actor)
                if scene.task=='catch' and (robot or tool) and target.startswith(('gate_','slide_')):
                    violation(count,'interfered_with_dispenser',target)
                if scene.task=='carry':
                    if actor=='ball_00' and target!='spoon':
                        violation(count,'ball_touched_other_surface',target)
                    if actor=='spoon' and target.startswith('obstacle_'):
                        violation(count,'spoon_braced_on_obstacle',target)
                if scene.task=='goalkeeper' and (robot or tool) and target.startswith('launcher'):
                    violation(count,'interfered_with_launcher',target)
                if scene.task=='curling' and role=='puck' and (actor=='pusher' or hand_stroke):
                    if hand_curling and actor=='pusher':
                        violation(count,'pusher_used_in_hand_trial',target)
                        continue
                    if target in curling_contacts:
                        continue
                    curling_contacts.add(target)
                    if hand_stroke:
                        from .curling_rules import inspect_hand_stroke
                        reason = inspect_hand_stroke(scene, trace.frames[count], target, row)
                        if reason:violation(count,reason,target)
                    if target not in last_puck or (count-last_puck[target])*dt>.04+1e-9:
                        strokes[target]=strokes.get(target,0)+1
                    last_puck[target]=count
                    if strokes[target]>1:violation(count,'puck_recontact_after_release',target)
                    if trace.frames[count].poses[target][1]>scene.parameters['release_line_y_m']:
                        reason = 'hand_contact_beyond_release_line' if hand_stroke else 'pusher_contact_beyond_release_line'
                        violation(count,reason,target)
        if len(curling_contacts)>1 and 'stroke_mode' in scene.parameters:
            for target in sorted(curling_contacts):violation(count,'pucks_pushed_simultaneously',target)
        if scene.task=='push':
            if first_slider_push is None and count <= decision_tick and ('pusher','slider') in pairs:
                first_slider_push = count
            for event in row.get('events',[]):
                if event.get('actual_contact') and set(actor_name(n) for n in event['actors'])=={'pusher','slider'}:
                    if any(abs(point['normal_world'][2])>.7 for point in event.get('points',[])):
                        violation(count,'pressed_slider_from_above','slider')
        if scene.task=='goalkeeper':
            if 'frame_contact_limit_s' in scene.parameters:
                frame_contact=any(
                    (a.startswith('robot:') or a=='paddle') and b in ('goalpost_0','goalpost_2','crossbar','goal_net')
                    for pair in pairs for a,b in (pair,pair[::-1]))
                frame_contact_ticks=frame_contact_ticks+1 if frame_contact else 0
                if frame_contact_ticks*dt>scene.parameters['frame_contact_limit_s']+1e-9:
                    violation(count,'sustained_goal_frame_contact','goal_frame')
            if tuple(sorted(('paddle','ball_00'))) in pairs:
                if start_tick is not None and count>start_tick and first_save_contact is None:
                    first_save_contact=count
                paddle_run+=1
                if paddle_run*dt>.30+1e-9:violation(count,'ball_trapped_by_paddle','ball_00')
            else:paddle_run=0
        if scene.task == 'carry' and count <= decision_tick and carry_intact:
            ball = frame.poses['ball_00']
            carry_intact = (not violations and scene.parameters['ball_radius_m']+.002 < ball[2]
                            <= scene.parameters['max_ball_height_m']+.002 and ball_on_spoon(scene.parameters, frame))
            if carry_intact and initial_distance > 0 and last_grasp.get('spoon') == count:
                carry_approach = max(carry_approach, 1-dist(ball[:2], goal)/initial_distance)
        count+=1
    if count!=frame_count or not 0<=decision_tick<count:
        raise ValueError('Contact and state frame counts disagree')
    requirements=[]
    if scene.task=='carry' and not carry_goal_held:
        requirements.append('spoon_not_held_at_goal')
    if scene.task=='goalkeeper':
        from .dynamic_evaluation import returned_to_field
        if first_save_contact is None:
            requirements.append('no_paddle_ball_contact')
        elif not returned_to_field(scene,trace.frames[first_save_contact:]):
            requirements.append('no_return_after_paddle_contact')
    if scene.task=='push' and first_slider_push is None:
        requirements.append('no_pusher_slider_contact')
    return {**({'unheld_tool_pucks':sorted(unheld_tool_pucks)} if unheld_tool_pucks else {}),
            **({'red_recovered': sorted(red_recovered)} if scene.task == 'catch' else {}),
            **({'paddle_contact_tick':first_save_contact} if scene.task == 'goalkeeper' else {}),
            **({'lifted_cargo': sorted(lifted_cargo)} if scene.task == 'train' else {}),
            **({'held_route_fraction': carry_approach} if scene.task == 'carry' else {}),
            **({'first_slider_push_tick':first_slider_push} if scene.task == 'push' else {}),
            'coverage_complete':True,'frames':count,'violations':violations,
            'missing_success_evidence':requirements,'puck_strokes':strokes,
            'contact_pair_ticks':{'|'.join(k):v for k,v in sorted(touches.items())},
            'rule_status':'development; contact thresholds require native calibration'}


def opposing_fingers(fingers):
    return any(n.endswith('/link7') and n[:-1]+'8' in fingers for n in fingers)


def audit_run(scene,trace,contact_path,clock_path):
    """Recompute the same rules from immutable artifacts in live/final audits."""
    import gzip,json
    import numpy as np
    from pathlib import Path
    from .geometry import corners
    from .dynamic_motion import motor_poses,train_contact_stop
    clock=json.loads(Path(clock_path).read_text())
    historical_curling = (scene.task=='curling' and clock['mode']=='token_reference_work_clock'
                          and clock.get('inference_latency_protocol')=='reference-work-v1'
                          and clock['start_physics_tick'] is None and clock['motor_tick']==0)
    if clock['dt']!=trace.dt or (clock['mode'] not in ('development_simulation_time_requests_pause', 'paused', 'running') and not historical_curling):
        raise ValueError('Apparatus clock contract differs from physics trace')
    start=clock['start_physics_tick']
    if start is not None and (type(start) is not int or not 0<=start<=round(trace.decision_end/trace.dt)):
        raise ValueError('Apparatus start is outside decision history')
    if scene.task in ('train','push') and start!=0:
        raise ValueError('Automatic apparatus must run from tick zero')
    expected=0 if start is None else len(trace.frames)-1-start
    stopped = set()
    if scene.parameters.get('contact_stop'):
        with gzip.open(contact_path,'rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if row['tick'] < len(trace.frames)-1 and train_contact_stop(row['pairs'],scene.parameters['kinematic']):
                    stopped.add(row['tick']+1)
        expected -= len(stopped)
    if clock['motor_tick']!=expected:raise ValueError('Apparatus motor clock is discontinuous')
    with gzip.open(contact_path,'rt',encoding='utf-8') as stream:
        result=audit(scene,(json.loads(line) for line in stream),trace,start_tick=start)
    if start is not None:
        motor_tick=0
        for tick,f in enumerate(trace.frames):
            if tick>start and tick not in stopped:
                motor_tick+=1
            for name,pose in motor_poses(scene,motor_tick*trace.dt).items():
                actual=f.poses[name]
                if not np.allclose(actual[:3],pose[:3],atol=2e-5,rtol=0) or abs(float(np.dot(actual[3:],pose[3:])))<1-1e-6:
                    raise ValueError('Motor target and recorded apparatus motion disagree: '+name)
    if scene.task in ('catch','goalkeeper'):
        result['armed_with_tool'] = False
        if start is None:result['missing_success_evidence'].append('apparatus_not_started')
        else:
            tool=scene.parameters['arming_tool'];f=trace.frames[start]
            elevated=corners(scene.mapping()[tool],f.poses[tool])[:,2].min()>.01
            with gzip.open(contact_path,'rt',encoding='utf-8') as stream:
                row=next(json.loads(line) for i,line in enumerate(stream) if i==start)
            fingers={n for pair in row['pairs'] if tool in pair for n in pair if n.startswith('robot:')}
            opposing=opposing_fingers(fingers)
            result['armed_with_tool'] = bool(elevated and opposing)
            if not elevated or not opposing:result['missing_success_evidence'].append('tool_not_held_before_start')
    return result
