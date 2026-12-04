"""CPU integration checks. These do not simulate native robot dynamics."""
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from robotower import scoring, materials, layouts
from robotower.calibration import TABLE, validate_table
from robotower.protocol import Episode, process_request
from test_boundary import response
from robotower.observation import packet, validate


def piece(z=0.):
    return {**materials.describe('block'), 'position':[0.,0.,z], 'orientation_wxyz':[1.,0.,0.,0.]}


def test_all_three_layouts_same_materials_no_overlap_inside_table():
    inventories=[layouts.inventory(i) for i in range(3)]
    assert len({tuple((n,k,tuple(xy)) for n,k,xy in p) for p in inventories})==3
    for parts in inventories:
        assert sorted((n,k) for n,k,_ in parts)==sorted((n,k) for n,k,_ in materials.inventory())
        boxes=[]
        for name,kind,xy in parts:
            lo,hi=np.asarray(materials.bounds(materials.shape(kind)))
            lo[:2]+=xy; hi[:2]+=xy
            assert np.all(lo[:2]>=TABLE['xy_bounds_m'][0])
            assert np.all(hi[:2]<=TABLE['xy_bounds_m'][1])
            for a,b in boxes:
                assert not np.all(np.minimum(b,hi)-np.maximum(a,lo)>0)
            boxes.append((lo,hi))


def test_table_rejects_center_height_mistaken_for_surface():
    table={'scale':TABLE['size_m'], 'default_pos':TABLE['center_world_m'],
           'default_ori':TABLE['orientation_wxyz']}
    validate_table(table)
    assert table['default_pos'][2]+table['scale'][2]/2 == pytest.approx(TABLE['top_z_m'])
    wrong=deepcopy(table);wrong['default_pos'][2]-=.025
    with pytest.raises(ValueError):validate_table(wrong)


def environment_methods():
    source=Path(scoring.__file__).with_name('environment.py').read_text()
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RoboTowerEnv')
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('evaluate','run_reward')]
    namespace={}
    exec(compile(ast.Module(body=methods,type_ignores=[]),'<native environment methods>', 'exec'),namespace)
    return namespace


def test_held_peak_then_release_final_score_stays_out_of_policy():
    # Execute the real budget handler and real environment evaluator against a
    # deterministic physics fixture: lift, release, submit. No real physics claim.
    peak=scoring.PeakHeight(); peak.observe({'block':piece()},0,0)
    e=Episode();current={'block':piece()}
    def execute(request):
        current['block']=piece(.5 if request['op']=='move' else 0.)
        e.physics_steps+=1
        peak.observe(current,0,e.physics_steps)
        return {'executed':True}
    for request in ({'op':'move','arm':'left_arm','tcp':[0,0,1]}, {'op':'gripper','arm':'left_arm','opening':1}, {'op':'submit','reason':'done'}):
        process_request(json.dumps(request),e,execute)
    assert peak.height_m == pytest.approx(.535)
    assert e.status=='submitted'
    env=SimpleNamespace(dt=.1,tabletop_z=0.,peak=peak,episode=e,evaluation_steps=0,
        evaluation_observer=None,physics_observer=None,_robot_collision_geometry=[1],
        snapshot=lambda:{'objects':deepcopy(current)},robot_bounds=lambda:[[[2,2,2],[3,3,3]]],
        sim_step=lambda render:None)
    methods=environment_methods(); result=methods['evaluate'](env)
    assert result['peak_height_m']==pytest.approx(.535)
    assert result['submission_height_m']==result['height_m']==pytest.approx(.035)
    assert methods['run_reward'](env)==[result['submission_height_m']]
    assert env.evaluation_steps==30
    public=response();public['state']['status']=e.status
    reply=packet('result',public['state'],public['control_template'],public['images'],public['camera_calibration'])
    validate(reply,wire=True)
    text=json.dumps(reply)
    assert 'peak_height_m' not in text and 'submission_height_m' not in text
    assert 'range_sensors' not in text and '_depth' not in text


def test_final_held_piece_scores_zero_but_peak_survives():
    peak=scoring.PeakHeight(); peak.observe({'a':piece(.5)},0,42)
    frames=[{'a':piece(.5)} for _ in range(31)]
    result=scoring.score(frames,[[[[0,0,.52],[.02,.02,.56]]]]*31,0,.1)
    assert result['height_m']==0 and peak.height_m==pytest.approx(.535)
    assert peak.physics_step==42


def test_rgb_capture_uses_only_encoder_extrinsics_and_three_rgb_files(tmp_path):
    from robotower.rgb import RGBCapture
    class Camera:
        def get_intrinsics_matrix(self): return np.array([[400.,0,320],[0,400.,240],[0,0,1]])
        def get_resolution(self): return (640,480)
        def get_world_pose(self,**kwargs): raise AssertionError('native world pose is forbidden')
    names=('cam_head','cam_left_wrist','cam_right_wrist')
    class Config(dict):
        __getattr__=dict.__getitem__
    configs={name:SimpleNamespace(camera=Config(mesh='pinhole',pos=[0,0,0],ori=[0,0,0],mount_link='tool')) for name in names}
    manager=SimpleNamespace(camera_names=[names],cameras=[[Camera() for _ in names]],camera_config=configs)
    robots=[SimpleNamespace(arm_name=a,arm_joints_name=['j'],gripper_joints_name=['g0','g1']) for a in ('left_arm','right_arm')]
    class Kinematics:
        def poses(self,joints):
            pose=np.eye(4);pose[0,3]=joints['j'];return {'tool':pose}
    feedback=SimpleNamespace(manager=SimpleNamespace(robot_list=robots),
        models={r.arm_name:Kinematics() for r in robots},bases={r.arm_name:np.eye(4) for r in robots})
    capture=RGBCapture(manager,feedback,tmp_path)
    state={'robot_joints':{r.arm_name:[.2] for r in robots},'robot_grippers':{r.arm_name:[0.,0.] for r in robots}}
    frames=[{'rgb':[{'data':np.zeros((480,640,4),dtype=np.uint8)}]} for _ in names]
    images,calibration=capture.capture('step0',frames,state)
    assert set(images)==set(names) and all(Path(p).is_file() for p in images.values())
    assert calibration['cam_left_wrist']['world_from_optical'][0][3]==.2
    assert calibration['cam_head']['world_from_optical'][0][3]==0
    state['robot_joints']['left_arm']=[.3]
    _,moved=capture.capture('step1',frames,state)
    assert moved['cam_left_wrist']['world_from_optical'][0][3]==.3
    assert moved['cam_right_wrist']==calibration['cam_right_wrist']
    frames[0]['distance_to_image_plane']=[{'data':np.ones((480,640))}]
    with pytest.raises(ValueError):capture.capture('forbidden',frames,state)



@pytest.mark.parametrize('bad_dt', [0, -0.1, float('nan'), float('inf')])
def test_invalid_evaluator_time_cannot_create_score(bad_dt):
    with pytest.raises(ValueError):
        scoring.score([{'a':piece()}]*31, [[[[2,2,2],[3,3,3]]]]*31, 0, bad_dt)


@pytest.mark.parametrize('box', [
    [[float('nan'),2,2],[3,3,3]], [[2,2,2],[float('inf'),3,3]],
    [[3,3,3],[2,2,2]], [[2,2],[3,3]],
])
def test_invalid_robot_bounds_cannot_award_height(box):
    with pytest.raises(ValueError,match='clearance bounds'):
        scoring.score([{'a':piece()}]*31, [[box]]*31, 0, .1)
