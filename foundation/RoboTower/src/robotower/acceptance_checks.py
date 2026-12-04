"""CPU-only, evidence-driven native acceptance. Missing evidence is not success."""
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from robotower.native_acceptance import digest, validate_requests, PHYSICAL_CASES
from robotower.observation_base import CAMERAS, ARMS
from robotower.scoring import score, vertices, rotation, PeakHeight


class Pending(Exception): pass


def require(value, message):
    if not value: raise ValueError(message)


def read(path): return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def close(actual, expected, tolerance=1e-9):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a,b,atol=tolerance,rtol=0), f'Expected {expected}; observed {actual}')


def table_scene(scene, base_z=.765):
    require(set(scene)=={'cuboid'} and set(scene['cuboid'])=={'table'}, 'Planner contains undeclared obstacles')
    table = scene['cuboid']['table']
    close(table['dims'], [3,3,.05])
    close(table['pose'][3:], [1,0,0,0])
    close(table['pose'][:2], [0,0])
    close(table['pose'][2]+table['dims'][2]/2+base_z, .765)


def check_sources(folder):
    from robotower.cli import runtime_lock
    source = folder/'native_source'
    hashes = read(source/'sha256.json')
    expected = {f'robotower/{p.name}' for p in Path(__file__).parent.iterdir()
                if p.is_file() and p.suffix in ('.py','.json')}
    require(set(hashes)==expected, 'Frozen package file set differs from verifier version')
    for relative, sha in hashes.items():
        require(digest(source/relative)==sha==digest(Path(__file__).parent/Path(relative).name),
                'Frozen source mismatch: '+relative)
    runtime = read(source/'runtime.json')
    require(runtime['lock']==runtime_lock(), 'Native runtime lock differs')
    checks = runtime['preflight']['checks']
    required = {'platform','python','native_source_unmodified','robodojo_revision','curobo_source'}
    require(required <= {r['check'] for r in checks} and all(r['passed'] is True for r in checks),
            'Native prerequisite report incomplete or failed')
    binding=runtime['binding']
    uuid=binding['gpu_uuid']
    require(type(uuid) is str and len(uuid)==32 and all(c in '0123456789abcdef' for c in uuid)
            and binding['cuda_device']=='cuda:0' and type(binding['vulkan_renderer_ordinal']) is int
            and binding['vulkan_renderer_ordinal']>=0 and binding['cuda_visibility_preserved'] is True
            and binding['render_max_gpu_count']==1, 'GPU identity evidence absent')
    return {'package_files_verified':len(hashes), 'runtime_commit':runtime['lock']['robodojo']['commit']}


def check_initialization(native, layout):
    from robotower.calibration import validate_table
    from robotower.layouts import inventory
    from robotower.materials import describe
    data = read(native/'initialization.json'); state=data['state']
    validate_table(data['table_asset']); close(data['dt_seconds'], .004)
    close(state['tabletop_z'], .765)
    require(state['physics_steps']==state['evaluation_steps']==state['interactions']==0, 'Not initial state')
    require(set(state['objects'])=={n for n,_,_ in inventory(layout)}, 'Wrong material inventory')
    for name, kind, xy in inventory(layout):
        obj=state['objects'][name]; specification=describe(kind)
        close(obj['position'][:2], xy, .005)  # settlement diagnostic, not a scoring threshold
        close(rotation(obj['orientation_wxyz']), np.eye(3), .01)
        require(obj['boxes']==specification['boxes'], 'Wrong material geometry')
        points=vertices(obj)
        require(abs(float(points[:,2].min())-.765)<=.003, 'Material not settled on table: '+name)
        live=data['physics_material_checks'][name]['physics_engine']
        for field in ('mass_kg','center_of_mass_local','inertia_local_kg_m2'):
            close(live[field], specification[field], 1e-7 if field!='inertia_local_kg_m2' else 1e-10)
    planners=read(native/'planner_input_audit.json')
    require(set(planners)==set(ARMS), 'Both planners required')
    for arm, planner in planners.items():
        table_scene(planner['fixed_scene'])
        close(planner['tabletop_world_z_m'], .765)
        require(digest(native/f'planner_{arm}.urdf')==planner['urdf_sha256'], 'Planner URDF hash mismatch')
    return {'tabletop_m':.765,'layout':layout,'materials':len(state['objects'])}


def check_wire(folder, manifest):
    from robotower.observation import validate
    wire=list(rows(folder/'wire.jsonl')); requests=manifest['requests']
    require(len(wire)==1+2*len(requests), 'Missing or extra wire records')
    responses=[wire[0]['response']]
    camera_audits=list(rows(folder/'native/native_rgb_audit.jsonl'))
    robot_audits=list(rows(folder/'native/native_observation_audit.jsonl'))
    require(len(camera_audits)==len(robot_audits)==len(requests)+1, 'Wire/audit sample count mismatch')
    require(responses[0]['event']=='ready', 'First packet is not ready')
    for i, request in enumerate(requests, 1):
        sent, received=wire[2*i-1], wire[2*i]
        require(sent=={'index':i,'request':request} and received['index']==i, 'Wire differs from frozen request plan')
        responses.append(received['response'])
    for i, response in enumerate(responses):
        validate(response, wire=True)
        require(response['event']==('ready' if i==0 else 'result'), 'Unexpected wire event')
        if i and manifest['case'] not in PHYSICAL_CASES and requests[i-1] is not None:
            require(response['feedback']['executed'] is True, 'Fixed acceptance action was not executed')
        for camera in CAMERAS:
            audit=camera_audits[i]['cameras'][camera]
            close(response['camera_calibration'][camera]['world_from_optical'],audit['world_from_optical'])
            close(response['camera_calibration'][camera]['intrinsic_matrix'],audit['intrinsic_matrix'])
        for arm in ARMS:
            observed=robot_audits[i]['arms'][arm]['observed_tcp']
            close(response['state']['robot_tcp'][arm]['position'],observed['position'])
            close(response['state']['robot_tcp'][arm]['orientation_wxyz'],observed['orientation_wxyz'])
        require(response['state']['interactions']==i and response['state']['remaining_budget']==100-i,
                'Wrong request accounting')
        if i<len(requests): require(response['state']['status']=='running', 'Premature terminal response')
        for camera in CAMERAS:
            # Original absolute path is not needed when the evidence is copied.
            from PIL import Image
            image=folder/'native'/Path(response['images'][camera]).name
            require(image.name==('initial' if i==0 else f'call_{i:05d}')+f'_{camera}.png', 'Unexpected image filename')
            with Image.open(image) as rgb:
                require(rgb.mode=='RGB' and rgb.size==(640,480), 'Wrong policy image shape'); rgb.load()
    episode=read(folder/'native/episode.json')
    terminal=responses[-1]['state']
    require(terminal['status']==('running' if manifest['case']=='interrupted' else episode['status']),
            'Final wire and native termination disagree')
    require(terminal['physics_steps']==episode['physics_steps'], 'Final wire physics clock mismatch')
    if manifest['case']=='early_submit':
        require(responses[1]['feedback']=={'executed':False,'error':'invalid_request'}, 'Invalid command not rejected')
    return {'responses':len(responses),'requests':len(requests)}


def check_calibration(native, count):
    tags=['initial']+[f'call_{i:05d}' for i in range(1,count+1)]
    robot=list(rows(native/'native_observation_audit.jsonl'))
    cameras=list(rows(native/'native_rgb_audit.jsonl'))
    require([r['tag'] for r in robot]==tags==[r['tag'] for r in cameras], 'Missing/duplicate calibration samples')
    max_position=0.; max_angle=0.; max_camera=0.
    positions={arm:[] for arm in ARMS}
    for row in robot:
        require(set(row['arms'])==set(ARMS), 'Missing arm audit')
        for arm,r in row['arms'].items():
            positions[arm].append(r['observed_tcp']['position'])
            p=float(np.linalg.norm(np.asarray(r['native_tcp_position'])-r['observed_tcp']['position']))
            relative=rotation(r['native_orientation_wxyz']).T @ rotation(r['observed_tcp']['orientation_wxyz'])
            a=math.acos(float(np.clip((np.trace(relative)-1)/2,-1,1)))
            require(math.isfinite(p) and p<=.001 and math.isfinite(a) and a<=math.radians(.1), 'TCP/FK mismatch')
            close(r['position_error_m'],p); close(r['orientation_error_rad'],a,1e-7)
            table_scene(r['planner_scene']); max_position=max(max_position,p); max_angle=max(max_angle,a)
    for row in cameras:
        require(set(row['cameras'])==set(CAMERAS), 'Missing camera audit')
        for r in row['cameras'].values():
            T=np.asarray(r['world_from_optical']); native_R=np.asarray(r['native_rotation'])
            close(T[3], [0,0,0,1]); close(T[:3,:3].T@T[:3,:3], np.eye(3), 1e-6)
            close(native_R.T@native_R, np.eye(3), 1e-6)
            p=float(np.linalg.norm(T[:3,3]-r['native_position']))
            rot=float(np.max(np.abs(T[:3,:3]-native_R)))
            require(math.isfinite(p) and p<.001 and math.isfinite(rot) and rot<.002, 'Camera extrinsic mismatch')
            close(r['position_error_m'],p); close(r['rotation_max_abs_error'],rot)
            close(r['intrinsic_matrix'],r['native_intrinsic_matrix'],1e-8)
            K=np.asarray(r['intrinsic_matrix']); require(K[0,0]>0 and K[1,1]>0, 'Invalid intrinsics')
            close(K[0,0],K[1,1],1e-3); close(K[2],[0,0,1]); max_camera=max(max_camera,p)
    return {'samples':len(tags),'max_tcp_error_m':max_position,'max_tcp_angle_rad':max_angle,
            'max_camera_position_error_m':max_camera,
            'tcp_motion_extent_m':{a:float(np.linalg.norm(np.ptp(np.asarray(points),axis=0))) for a,points in positions.items()}}


def check_termination(folder, manifest):
    e=read(folder/'native/episode.json'); p=read(folder/'process.json')
    case=manifest['case']; count=len(manifest['requests'])
    expected='interrupted' if case=='interrupted' else 'budget_exhausted' if case.startswith('layout_') else 'submitted'
    require(e['status']==expected and e['used']==count and e['budget']==100, 'Incorrect termination')
    require(e['layout_id']==manifest['layout'], 'Wrong native layout')
    if case not in PHYSICAL_CASES:
        waits=sum(r is not None and r['op']=='wait' for r in manifest['requests'])
        require(e['physics_steps']==waits, 'Fixed waits did not advance exactly one tick each')
    require(p['still_running'] is False and type(p['returncode']) is int, 'Native process still unresolved')
    require(not (folder/'capture_error.json').exists() and not (folder/'native/error.json').exists(), 'Unexpected infrastructure error')
    if expected=='interrupted':
        require(e['submission_height_m'] is None and not (folder/'native/score.json').exists(), 'Interrupted run has a final score')
        require(e['evaluation_steps']==0, 'Interrupted EOF unexpectedly evaluated')
    else:
        require(p['returncode']==0 and e['evaluation_steps']==2500, 'Incomplete 10 second acceptance tail')
        s=read(folder/'native/score.json'); require(s['termination']==expected, 'Score termination mismatch')
        close(e['submission_height_m'],s['height_m']); close(s['submission_height_m'],s['height_m'])
    return {'status':expected,'interactions':count,'physics_steps':e['physics_steps']}


def check_peak(native):
    e=read(native/'episode.json'); initial=read(native/'initialization.json')['state']
    peak=PeakHeight(); peak.observe(initial['objects'],.765,0)
    count=0; previous=(0,0)
    for row in rows(native/'physics_trace.jsonl'):
        state=row['state']; tick, evaluation=state['physics_steps'],state['evaluation_steps']
        require(set(state['objects'])==set(initial['objects']), 'Material set changed during trajectory')
        require(all(obj['boxes']==initial['objects'][name]['boxes'] for name,obj in state['objects'].items()),
                'Material geometry changed during trajectory')
        expected=(previous[0]+1,0) if evaluation==0 else (previous[0],previous[1]+1)
        require((tick,evaluation)==expected, 'Missing/duplicate physics trace tick')
        if evaluation==0: peak.observe(state['objects'],.765,tick)
        close(row['peak_height_m'],peak.height_m)
        previous=(tick,evaluation); count+=1
    require(previous==(e['physics_steps'],e['evaluation_steps']), 'Incomplete physics trace')
    close(e['peak_height_m'],peak.height_m)
    if e['status']!='interrupted':
        s=read(native/'score.json'); close(s['peak_height_m'],peak.height_m)
        require(s['peak_physics_step']==peak.physics_step, 'Peak timestamp mismatch')
    return {'peak_height_m':peak.height_m,'peak_physics_step':peak.physics_step,'trace_steps':count}


def evaluation_scores(native):
    e=read(native/'episode.json')
    if e['status']=='interrupted': return {}, []
    trace=list(rows(native/'evaluation_trace.jsonl'))
    require(len(trace)==2501, 'Require complete 0..10 s evaluator trace')
    for i,row in enumerate(trace):
        require(row['state']['evaluation_steps']==i and row['state']['physics_steps']==e['physics_steps'],
                'Evaluation clock mismatch')
        close(row['state']['tabletop_z'], .765)
    # Link the independently logged scoring window to the same per-tick trajectory.
    matched=0
    for row in rows(native/'physics_trace.jsonl'):
        state=row['state']; index=state['evaluation_steps']
        if index:
            require(0 < index < len(trace) and state['objects']==trace[index]['state']['objects'],
                    'Scoring and physics traces disagree')
            matched+=1
    require(matched==2500, 'Scoring window not backed by every physics tick')
    frames=[r['state']['objects'] for r in trace]; bounds=[r['robot_bounds'] for r in trace]
    results={str(seconds):score(frames[:seconds*250+1],bounds[:seconds*250+1],.765,.004)
             for seconds in (3,5,10)}
    saved=read(native/'score.json')
    for key, value in results['3'].items():
        require(saved[key]==value, 'Recorded score differs from trace replay: '+key)
    close(e['submission_height_m'],results['3']['height_m'])
    return results, trace


def check_scores(native):
    results,_=evaluation_scores(native)
    return {'official_window_seconds':3, 'diagnostic_heights_m':{k:v['height_m'] for k,v in results.items()},
            'interrupted_without_score':not bool(results)}


def check_video(native):
    import imageio_ffmpeg
    e=read(native/'episode.json'); report=read(native/'videos/recording.json')
    log=list(rows(native/'videos/frames.jsonl')); ticks=e['physics_steps']+e['evaluation_steps']
    count=ticks//10+1
    require(report['videos']==[f'{c}.mp4' for c in CAMERAS], 'Missing, reordered or extra camera video')
    require(report['physics_steps']==ticks and report['frames']==count==len(log), 'Video/log coverage mismatch')
    close(report['fps'],25); close(report['duration_seconds'],count/25)
    require(report['timebase']=='simulation' and report['planning_wall_time_included'] is False, 'Wrong video timebase')
    for i,row in enumerate(log):
        require(row['frame']==i and row['physics_tick']==i*10, 'Video frame sequence gap')
        close(row['simulation_seconds'],i*.04)
        state=row['state']; require(state['physics_steps']+state['evaluation_steps']==i*10, 'Unsynchronized video state')
        phase='initial' if i==0 else 'interaction' if state['evaluation_steps']==0 else 'evaluation' if state['evaluation_steps']<=750 else 'diagnostic_tail'
        require(row['phase']==phase, 'Video phase mismatch')
    hashes={}
    for camera in CAMERAS:
        path=native/'videos'/f'{camera}.mp4'
        # -xerror makes corrupt/truncated packets fatal, rather than conceal errors.
        decoded=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(path),
                                '-map','0:v:0','-f','null','-'],capture_output=True,timeout=300)
        require(decoded.returncode==0, 'Video decoder failure: '+camera)
        reader=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24')
        try:
            meta=next(reader); close(meta['fps'],25,1e-6)
            require(tuple(meta['size'])==(640,480), 'Wrong video resolution')
            actual=sum(1 for _ in reader)
        finally: reader.close()
        require(actual==count, 'Decoded frame count mismatch: '+camera)
        hashes[camera]=digest(path)
    return {'decoded_frames_per_camera':count,'last_sample_seconds':(count-1)/25,
            'encoded_duration_seconds':count/25,'video_sha256':hashes}


def check_scenario(native, manifest):
    case=manifest['case']
    if case not in PHYSICAL_CASES: return {'case':case,'physical_scene_required':False}
    results, trace=evaluation_scores(native); targets=set(manifest['targets'])
    require(targets <= set(trace[0]['state']['objects']), 'Target missing from trace')
    components=[c for c in results['3']['components'] if targets & set(c['objects'])]
    if case=='stable_stack':
        require(len(targets)>=2 and len(components)==1 and targets<=set(components[0]['objects'])
                and components[0]['eligible'] and components[0]['height_m']>.05, 'No eligible multi-piece stack')
    elif case=='held_airborne':
        require(all(not c['eligible'] and {'not_table_supported','robot_not_clear'}<=set(c['reasons']) for c in components),
                'Airborne targets were not rejected for support and robot clearance')
        for row in trace[:751]:
            require(all(vertices(row['state']['objects'][n])[:,2].min()>.775 for n in targets), 'Target was not held aloft for 3 s')
        e=read(native/'episode.json'); require(e['peak_height_m']>e['submission_height_m'], 'Held peak not distinguished from score')
    elif case=='robot_supported':
        require(all('robot_not_clear' in c['reasons'] and 'not_table_supported' not in c['reasons'] for c in components),
                'Expected table-connected but robot-braced target')
    else:
        points=np.array([np.concatenate([vertices(row['state']['objects'][n]) for n in sorted(targets)])
                         for row in trace[500:]])
        drift=float(np.linalg.norm(np.ptp(points,axis=0),axis=1).max())
        require(drift>.002, 'No late collapse/motion in the 2..10 s trace')
        eligible3={n for c in components if c['eligible'] for n in c['objects']}&targets
        later_bad={n for t in ('5','10') for c in results[t]['components'] if not c['eligible'] for n in c['objects']}&targets
        height3=max((c['height_m'] for c in components if c['eligible']),default=0.)
        later_heights=[max((c['height_m'] for c in results[t]['components']
                           if c['eligible'] and targets & set(c['objects'])),default=0.) for t in ('5','10')]
        require(not eligible3 or (not later_bad and min(later_heights)>=height3-.002),
                '3 s accepted a target that later fell or became unstable; threshold review required')
    return {'case':case,'targets':sorted(targets),'classification_verified':True}


def check_physical_review(folder, manifest):
    if manifest['case'] not in PHYSICAL_CASES: return {'required':False}
    path=folder/'physical-review.json'
    if not path.exists(): raise Pending('Review three native videos: real grasp/support/collapse and collision behavior need visual evidence')
    review=read(path)
    require(review['case']==manifest['case'] and review['reviewer'].strip() and review['observations'].strip(), 'Unattributed scene review')
    require(review['confirmed_physical_scene'] is True and review['robot_table_collision_ok'] is True,
            'Physical scene/collision review failed')
    require(set(review['videos'])==set(CAMERAS), 'Review all three videos')
    for camera,item in review['videos'].items():
        require(item['sha256']==digest(folder/'native/videos'/f'{camera}.mp4'), 'Review refers to another video')
        require(type(item['start_frame']) is int and type(item['end_frame']) is int
                and 0<=item['start_frame']<item['end_frame']<read(folder/'native/videos/recording.json')['frames'],
                'Invalid reviewed frame interval')
    return {'reviewer':review['reviewer'],'observations':review['observations'], 'manual_review':True}


def verify_case(folder, expected_case=None):
    folder=Path(folder); checks=[]
    def check(name, work):
        try: detail=work(); status='passed'
        except (Pending, FileNotFoundError) as exc: detail={'reason':str(exc)}; status='pending'
        except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, StopIteration, subprocess.SubprocessError) as exc:
            detail={'reason':str(exc)}; status='failed'
        checks.append({'check':name,'status':status,'detail':detail})
    try:
        manifest=read(folder/'capture.json')
        require(manifest['kind']=='native_acceptance' and manifest['model_calls']==0
                and manifest['leaderboard_episode'] is False, 'Not native acceptance evidence')
        validate_requests(manifest['case'],manifest['requests'],manifest['targets'])
        require(expected_case is None or manifest['case']==expected_case, 'Wrong suite slot')
        expected_layout=int(manifest['case'][-1]) if manifest['case'].startswith('layout_') else 0
        require(manifest['layout']==expected_layout, 'Wrong declared layout')
    except (FileNotFoundError,ValueError,KeyError,TypeError) as exc:
        return {'status':'pending' if isinstance(exc,FileNotFoundError) else 'failed','checks':[], 'reason':str(exc)}
    native=folder/'native'
    check('source_and_runtime',lambda:check_sources(folder))
    check('table_layout_materials_planners',lambda:check_initialization(native,manifest['layout']))
    check('wire_and_rgb',lambda:check_wire(folder,manifest))
    check('camera_and_tcp_calibration',lambda:check_calibration(native,len(manifest['requests'])))
    check('termination',lambda:check_termination(folder,manifest))
    check('per_tick_peak',lambda:check_peak(native))
    check('score_replay_3_5_10_seconds',lambda:check_scores(native))
    check('three_complete_videos',lambda:check_video(native))
    check('physical_scenario',lambda:check_scenario(native,manifest))
    check('physical_video_review',lambda:check_physical_review(folder,manifest))
    states={c['status'] for c in checks}
    status='failed' if 'failed' in states else 'pending' if 'pending' in states else 'passed'
    return {'status':status,'case':manifest['case'],'native_acceptance_passed':status=='passed',
            'real_hardware_validated':False,'checks':checks}
