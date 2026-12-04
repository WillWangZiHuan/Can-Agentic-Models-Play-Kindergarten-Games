"""Synthetic evidence tests only. None of these files certify native physics."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from robotower import acceptance_checks as checks
from robotower.native_acceptance import (CASES, default_requests, validate_requests, verify_suite,
                                         write_json, digest, main)
from robotower.materials import describe
from robotower.scoring import PeakHeight, score


def jsonl(path, values):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(v)+'\n' for v in values))


def cube(z=.765,x=0):
    return {**describe('block'),'position':[x,0,z],'orientation_wxyz':[1,0,0,0]}


def scene():
    return {'cuboid':{'table':{'dims':[3,3,.05],'pose':[0,0,-.025,1,0,0,0]}}}


def calibration_files(path, count=1):
    robot=[]; cameras=[]
    for tag in ['initial']+[f'call_{i:05d}' for i in range(1,count+1)]:
        robot.append({'tag':tag,'arms':{a:{'native_tcp_position':[0,0,1],
            'native_orientation_wxyz':[1,0,0,0], 'observed_tcp':{'position':[0,0,1],
            'orientation_wxyz':[1,0,0,0]},'position_error_m':0.,'orientation_error_rad':0.,
            'planner_scene':scene(),'passed':True} for a in checks.ARMS}})
        cameras.append({'tag':tag,'cameras':{c:{'native_position':[0,0,0],
            'native_rotation':np.eye(3).tolist(),'world_from_optical':np.eye(4).tolist(),
            'intrinsic_matrix':[[300,0,320],[0,300,240],[0,0,1]],
            'native_intrinsic_matrix':[[300,0,320],[0,300,240],[0,0,1]],
            'position_error_m':0.,'rotation_max_abs_error':0.,'passed':True} for c in checks.CAMERAS}})
    jsonl(path/'native_observation_audit.jsonl',robot); jsonl(path/'native_rgb_audit.jsonl',cameras)
    return robot,cameras


def test_empty_suite_is_pending_without_native_imports(tmp_path):
    import sys
    result=verify_suite(tmp_path)
    assert result['status']=='pending' and not result['native_acceptance_passed']
    assert set(result['cases'])==set(CASES)
    assert 'isaacsim' not in sys.modules
    assert main(['verify','--suite',str(tmp_path),'--report',str(tmp_path/'report.json')])==2
    with pytest.raises(ValueError,match='new report'):
        main(['verify','--suite',str(tmp_path),'--report',str(tmp_path/'report.json')])


def test_fixed_plans_exercise_real_protocol():
    from robotower.protocol import Episode, process_request
    for case in CASES[:6]:
        episode=Episode(); requests=default_requests(case)
        validate_requests(case,requests,[])
        executions=[]
        for request in requests:
            process_request(json.dumps(request),episode,lambda r:executions.append(r) or {})
        if case=='interrupted': episode.interrupt()
        assert episode.used==len(requests)
        assert episode.status==('interrupted' if case=='interrupted' else 'budget_exhausted' if case.startswith('layout_') else 'submitted')
        with pytest.raises(RuntimeError):process_request('{"op":"wait"}',episode,lambda _:pytest.fail('executed after terminal'))
    assert len(default_requests('layout_0'))==100
    assert len(default_requests('final_submit'))==100


@pytest.mark.parametrize('requests,targets', [([{'op':'observe'},{'op':'submit'}],['block_0']),
    ([{'op':'gripper','arm':'left_arm','position':0}],[]),
    ([{'op':'submit'}],['unknown']),([],['block_0'])])
def test_no_fake_physical_plan(requests,targets):
    with pytest.raises((ValueError,KeyError)):validate_requests('held_airborne',requests,targets)


def test_calibration_recomputes_errors_and_ignores_passed_flags(tmp_path):
    robot,cameras=calibration_files(tmp_path)
    assert checks.check_calibration(tmp_path,1)['samples']==2
    robot[0]['arms']['left_arm']['native_tcp_position'][2]+=.003
    jsonl(tmp_path/'native_observation_audit.jsonl',robot)
    with pytest.raises(ValueError,match='TCP'):checks.check_calibration(tmp_path,1)
    calibration_files(tmp_path)
    cameras[0]['cameras']['cam_head']['world_from_optical'][0][3]=.005
    jsonl(tmp_path/'native_rgb_audit.jsonl',cameras)
    with pytest.raises(ValueError,match='extrinsic'):checks.check_calibration(tmp_path,1)


@pytest.mark.parametrize('mutation', ['missing','duplicate','intrinsics','obstacle','nan'])
def test_bad_calibration_evidence_rejected(tmp_path,mutation):
    robot,cameras=calibration_files(tmp_path)
    if mutation=='missing': cameras[0]['cameras'].pop('cam_right_wrist')
    if mutation=='duplicate': cameras[1]['tag']='initial'
    if mutation=='intrinsics': cameras[0]['cameras']['cam_head']['native_intrinsic_matrix'][0][0]=301
    if mutation=='obstacle': robot[0]['arms']['left_arm']['planner_scene']['cuboid']['hidden_block']={}
    if mutation=='nan': robot[0]['arms']['left_arm']['native_tcp_position'][0]=float('nan')
    jsonl(tmp_path/'native_observation_audit.jsonl',robot); jsonl(tmp_path/'native_rgb_audit.jsonl',cameras)
    with pytest.raises(ValueError):checks.check_calibration(tmp_path,1)


def peak_files(path):
    initial={'objects':{'a':cube()},'physics_steps':0,'evaluation_steps':0}
    write_json(path/'initialization.json',{'state':initial})
    states=[]
    for tick, evaluation, height in [(1,0,.5),(2,0,0),(2,1,1.)]:
        states.append({'state':{'objects':{'a':cube(.765+height)},'physics_steps':tick,'evaluation_steps':evaluation},'peak_height_m':.535})
    jsonl(path/'physics_trace.jsonl',states)
    write_json(path/'episode.json',{'status':'submitted','physics_steps':2,'evaluation_steps':1,'peak_height_m':.535})
    write_json(path/'score.json',{'peak_height_m':.535,'peak_physics_step':1})
    return states


def test_peak_includes_airborne_excludes_diagnostic_tail(tmp_path):
    peak_files(tmp_path)
    result=checks.check_peak(tmp_path)
    assert result['peak_height_m']==pytest.approx(.535) and result['peak_physics_step']==1


@pytest.mark.parametrize('mutation',['gap','fake_peak','missing_tail'])
def test_peak_trace_faults(tmp_path,mutation):
    states=peak_files(tmp_path)
    if mutation=='gap': states[0]['state']['physics_steps']=2
    if mutation=='fake_peak': states[2]['peak_height_m']=1.035
    if mutation=='missing_tail': states.pop()
    jsonl(tmp_path/'physics_trace.jsonl',states)
    with pytest.raises(ValueError):checks.check_peak(tmp_path)


def evaluation_files(path):
    obj={'a':cube()}; robot=[[[2,2,2],[3,3,3]]]
    states=[{'state':{'objects':obj,'physics_steps':1,'evaluation_steps':i,'tabletop_z':.765},'robot_bounds':robot} for i in range(2501)]
    jsonl(path/'evaluation_trace.jsonl',states)
    jsonl(path/'physics_trace.jsonl',[{'state':row['state']} for row in states[1:]])
    s=score([obj]*751,[robot]*751,.765,.004)
    write_json(path/'score.json',s)
    write_json(path/'episode.json',{'status':'submitted','physics_steps':1,'submission_height_m':s['height_m']})
    return states


def test_real_scorer_replay_and_tamper_detection(tmp_path):
    evaluation_files(tmp_path)
    result=checks.check_scores(tmp_path)
    assert all(h==pytest.approx(.035) for h in result['diagnostic_heights_m'].values())
    saved=checks.read(tmp_path/'score.json'); saved['height_m']=.99; write_json(tmp_path/'score.json',saved)
    with pytest.raises(ValueError,match='trace replay'):checks.check_scores(tmp_path)


def test_incomplete_evaluation_tail_not_accepted(tmp_path):
    states=evaluation_files(tmp_path); states.pop(100)
    jsonl(tmp_path/'evaluation_trace.jsonl',states)
    with pytest.raises(ValueError,match='complete'):checks.check_scores(tmp_path)


def video_files(path, frames=3):
    import imageio_ffmpeg
    directory=path/'videos';directory.mkdir()
    pixels=np.zeros((480,640,3),dtype=np.uint8)
    for camera in checks.CAMERAS:
        writer=imageio_ffmpeg.write_frames(str(directory/f'{camera}.mp4'),(640,480),fps=25,
                                           codec='libx264',output_params=['-threads','1'])
        writer.send(None)
        for i in range(frames):writer.send(pixels+i)
        writer.close()
    write_json(path/'episode.json',{'physics_steps':20,'evaluation_steps':0})
    write_json(directory/'recording.json',{'videos':[f'{c}.mp4' for c in checks.CAMERAS],
        'fps':25,'frames':3,'physics_steps':20,'duration_seconds':.12,'timebase':'simulation','planning_wall_time_included':False})
    jsonl(directory/'frames.jsonl',[{'frame':i,'physics_tick':i*10,'simulation_seconds':i*.04,
        'state':{'physics_steps':i*10,'evaluation_steps':0},'phase':'initial' if i==0 else 'interaction'} for i in range(3)])


def test_real_video_decode_and_initial_frame_accounting(tmp_path):
    video_files(tmp_path)
    result=checks.check_video(tmp_path)
    assert result['decoded_frames_per_camera']==3
    assert result['encoded_duration_seconds']==.12 and result['last_sample_seconds']==.08
    path=tmp_path/'videos/cam_left_wrist.mp4'; path.write_bytes(path.read_bytes()[:100])
    with pytest.raises(ValueError,match='decoder'):checks.check_video(tmp_path)


def test_missing_video_frame_fails_even_if_metadata_claims_success(tmp_path):
    video_files(tmp_path,frames=2)
    with pytest.raises(ValueError,match='frame count'):checks.check_video(tmp_path)


def test_wrong_frame_clock_fails(tmp_path):
    video_files(tmp_path)
    log=list(checks.rows(tmp_path/'videos/frames.jsonl'));log[1]['physics_tick']=11
    jsonl(tmp_path/'videos/frames.jsonl',log)
    with pytest.raises(ValueError,match='sequence'):checks.check_video(tmp_path)


def test_missing_native_evidence_cannot_pass(tmp_path):
    write_json(tmp_path/'capture.json',{'kind':'native_acceptance','case':'layout_0','layout':0,
        'model_calls':0,'leaderboard_episode':False,'targets':[],'requests':default_requests('layout_0')})
    result=checks.verify_case(tmp_path)
    assert result['status']=='pending' and not result['native_acceptance_passed']
    write_json(tmp_path/'native_observation_audit.jsonl',{'passed':True})
    assert checks.verify_case(tmp_path)['status']=='pending'


def test_scene_classification_cannot_be_satisfied_by_unrelated_stock(monkeypatch,tmp_path):
    manifest={'case':'stable_stack','targets':['block_0','block_1']}
    fake={'3':{'components':[{'objects':['stock'],'eligible':True,'height_m':.1},
        {'objects':['block_0','block_1'],'eligible':False,'height_m':.07,'reasons':['robot_not_clear']}]}}
    trace=[{'state':{'objects':{'block_0':cube(),'block_1':cube()}}}]
    monkeypatch.setattr(checks,'evaluation_scores',lambda _: (fake,trace))
    with pytest.raises(ValueError,match='eligible'):checks.check_scenario(tmp_path,manifest)
    fake['3']['components'][1]['eligible']=True
    assert checks.check_scenario(tmp_path,manifest)['classification_verified']


def test_physical_review_is_required_and_not_auto_filled(tmp_path):
    with pytest.raises(checks.Pending):checks.check_physical_review(tmp_path,{'case':'held_airborne'})


def test_source_hashes_are_checked_against_installed_verifier(tmp_path):
    import shutil
    from robotower.cli import runtime_lock
    folder=tmp_path/'native_source';source=folder/'robotower';source.mkdir(parents=True)
    hashes={}
    for path in Path(checks.__file__).parent.iterdir():
        if path.is_file() and path.suffix in ('.py','.json'):
            shutil.copyfile(path,source/path.name);hashes['robotower/'+path.name]=digest(path)
    write_json(folder/'sha256.json',hashes)
    write_json(folder/'runtime.json',{'lock':runtime_lock(),'binding':{'gpu_uuid':'0'*32,'cuda_device':'cuda:0','vulkan_renderer_ordinal':0,'cuda_visibility_preserved':True,'render_max_gpu_count':1},'preflight':{'checks':[
        {'check':n,'passed':True} for n in ('platform','python','native_source_unmodified','robodojo_revision','curobo_source')]}})
    assert checks.check_sources(tmp_path)['package_files_verified']==len(hashes)
    (source/'run.py').write_text('changed')
    with pytest.raises(ValueError,match='source mismatch'):checks.check_sources(tmp_path)


def test_diagnostic_tail_never_changes_control_peak_or_official_score():
    from robotower.native_acceptance import extend_evaluation_tail
    events=[]
    class Env:
        dt=.004
        evaluation_steps=750
        final_evaluation={'height_m':.035,'peak_height_m':.535}
        def sim_step(self,render): events.append('physics')
        def physics_observer(self): events.append(('video',self.evaluation_steps))
        def snapshot(self): return {'evaluation_steps':self.evaluation_steps}
        def robot_bounds(self): return [[[0,0,0],[1,1,1]]]
        def evaluation_observer(self,state,bounds): events.append(('trace',state['evaluation_steps']))
    env=Env(); frozen=deepcopy(env.final_evaluation)
    extend_evaluation_tail(env)
    assert env.evaluation_steps==2500 and env.final_evaluation==frozen
    assert len(events)==1750*3 and events[-1]==('trace',2500)
    with pytest.raises(ValueError,match='completed official'):extend_evaluation_tail(env)


@pytest.mark.parametrize('case,scenario,expected_count', [('layout_0','normal',100),
    ('final_submit','normal',100),('early_submit','normal',3),('interrupted','normal',1),
    ('layout_0','lost_reply',1)])
def test_capture_subprocess_no_replay_and_no_fake_native_pass(tmp_path,monkeypatch,case,scenario,expected_count):
    import sys
    from robotower.native_acceptance import capture
    from robotower import policy_io
    actual=policy_io.RobotProcess
    fixture=Path(__file__).parent/'fixtures/offline_robot.py'
    output=tmp_path/case
    monkeypatch.delenv('ROBOTOWER_API_KEY',raising=False)
    def process(command,stderr_path,timeout):
        return actual([sys.executable,str(fixture),'--output',str(output/'native'),'--scenario',scenario],
                      stderr_path,timeout)
    monkeypatch.setattr(policy_io,'RobotProcess',process)
    args=SimpleNamespace(case=case,requests=None,targets=[],output=output,robodojo_root=tmp_path,timeout=30)
    if scenario=='lost_reply':
        with pytest.raises(RuntimeError,match='reply'):capture(args)
        assert (output/'capture_error.json').exists()
    else:
        assert capture(args)==2  # synthetic child is deliberately not native evidence
        assert checks.read(output/'acceptance.json')['status']!='passed'
    assert len(list(checks.rows(output/'native/requests.jsonl')))==expected_count
    assert checks.read(output/'process.json')['still_running'] is False
    with pytest.raises(FileExistsError):capture(args)


def test_score_trace_from_another_trajectory_rejected(tmp_path):
    evaluation_files(tmp_path)
    physics=list(checks.rows(tmp_path/'physics_trace.jsonl'))
    physics[100]['state']['objects']['a']['position'][0]=.1
    jsonl(tmp_path/'physics_trace.jsonl',physics)
    with pytest.raises(ValueError,match='traces disagree'):checks.check_scores(tmp_path)


def test_late_settled_collapse_still_requires_threshold_review(tmp_path,monkeypatch):
    manifest={'case':'slow_collapse','targets':['a']}
    results={str(t):{'components':[{'objects':['a'],'eligible':True,'height_m':h}]} for t,h in [(3,.1),(5,.035),(10,.035)]}
    trace=[{'state':{'objects':{'a':cube(.830 if i<800 else .765)}}} for i in range(2501)]
    monkeypatch.setattr(checks,'evaluation_scores',lambda _: (results,trace))
    with pytest.raises(ValueError,match='threshold review'):checks.check_scenario(tmp_path,manifest)


def test_actual_wire_calibration_is_bound_to_audit(tmp_path):
    import importlib.util
    from robotower.protocol import Episode
    spec=importlib.util.spec_from_file_location('acceptance_wire_fixture',Path(__file__).parent/'fixtures/offline_robot.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    native=tmp_path/'native';native.mkdir()
    robot,cameras=calibration_files(native,1)
    episode=Episode();responses=[]
    for index in range(2):
        episode.used=index;episode.physics_steps=index
        response=module.public(native,episode,{'executed':True} if index else None)
        for camera in checks.CAMERAS:
            old=Path(response['images'][camera]);new=native/(('initial' if index==0 else 'call_00001')+f'_{camera}.png')
            old.rename(new);response['images'][camera]=str(new)
            camera_audit=cameras[index]['cameras'][camera]
            camera_audit['intrinsic_matrix']=response['camera_calibration'][camera]['intrinsic_matrix']
            camera_audit['native_intrinsic_matrix']=camera_audit['intrinsic_matrix']
        for arm in checks.ARMS: robot[index]['arms'][arm]['observed_tcp']=response['state']['robot_tcp'][arm]
        responses.append(response)
    manifest={'case':'interrupted','requests':default_requests('interrupted')}
    records=[{'response':responses[0]},{'index':1,'request':manifest['requests'][0]},{'index':1,'response':responses[1]}]
    jsonl(tmp_path/'wire.jsonl',records)
    jsonl(native/'native_rgb_audit.jsonl',cameras);jsonl(native/'native_observation_audit.jsonl',robot)
    write_json(native/'episode.json',{'status':'interrupted','physics_steps':1})
    assert checks.check_wire(tmp_path,manifest)['requests']==1
    records[-1]['response']['camera_calibration']['cam_left_wrist']['world_from_optical'][0][3]=.1
    jsonl(tmp_path/'wire.jsonl',records)
    with pytest.raises(ValueError,match='Expected'):checks.check_wire(tmp_path,manifest)


def test_tail_requires_audit_without_starting_runtime(tmp_path):
    from robotower.cli import main as cli_main
    with pytest.raises(SystemExit) as exc:
        cli_main(['run','--robodojo-root',str(tmp_path),'--output',str(tmp_path/'new'),'--acceptance-tail'])
    assert exc.value.code==2 and not (tmp_path/'new').exists()
