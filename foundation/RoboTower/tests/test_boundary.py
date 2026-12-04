from copy import deepcopy
import numpy as np
import pytest
from robotower import observation, observation_base
from robotower.commands import validate_control



def response():
    state = {'robot_joints': {}, 'robot_grippers': {}, 'robot_tcp': {},
             'status': 'running', 'physics_steps': 0, 'interactions': 0, 'remaining_budget': 100}
    controls = {}
    for arm, x in zip(observation.ARMS, [-.3, .3], strict=True):
        state['robot_joints'][arm] = [0.] * 6
        state['robot_grippers'][arm] = [.02, .02]
        state['robot_tcp'][arm] = {'position': [x, -.2, 1.], 'orientation_wxyz': [1., 0., 0., 0.],
            'base_position': [x, -.45, .765], 'gripper_joints': [.02, .02]}
    for key in observation_base.CONTROLS:
        controls[key] = {'position': [0.] * (6 if 'arm' in key else 2),
                         'velocity': [0.] * (6 if 'arm' in key else 2)}
    sensors = {camera: {'intrinsic_matrix': [[400., 0., 320.], [0., 400., 240.], [0., 0., 1.]],
                       'world_from_optical': np.eye(4).tolist()}
               for camera in observation.CAMERAS}
    robot_model = {arm: {'urdf_sha256': 'a'*64, 'base_pose': [0,0,0,1,0,0,0],
        'tcp_bias_m': .145, 'ee_link': 'tip', 'root_link': 'base',
        'arm_joint_names': [f'j{i}' for i in range(6)], 'gripper_joint_names': ['g0','g1'],
        'joints': [{'name':'j0','type':'revolute','parent':'base','child':'tip',
                    'parent_from_joint': np.eye(4).tolist(), 'axis': [0,0,1]}]}
        for arm in observation.ARMS}
    return observation.packet('ready', state, controls,
        {name: name + '.png' for name in observation.IMAGE_LABELS}, sensors, robot_model=robot_model)


def test_complete_public_reply_has_only_three_rgb_views():
    value = response()
    assert len(value['images']) == 3
    assert observation.validate(value, wire=True) is value
    assert 'images' not in __import__('json').loads(observation.model_text(value))


@pytest.mark.parametrize('location', ['envelope', 'state', 'feedback', 'sensor', 'calibration'])
def test_privileged_or_undeclared_fields_are_rejected(location):
    value = deepcopy(response())
    if location == 'envelope': value['object_truth'] = {'mass': 1}
    elif location == 'state': value['state']['objects'] = {}
    elif location == 'feedback': value['feedback'] = {'executed': True, 'grasp_success': True}
    elif location == 'sensor': value['camera_calibration']['cam_head']['segmentation_ids'] = []
    else: value['calibration']['hidden_friction'] = .5
    with pytest.raises(observation.BoundaryError):
        observation.validate(value, wire=True)


def test_joint_commands_reject_hidden_fields_and_nonfinite_targets():
    expected = {'left_arm_joint_state': {'position': [0.] * 6}}
    with pytest.raises(ValueError):
        validate_control({'left_arm_joint_state': {'position': [0.] * 6, 'truth': 1}}, expected)
    with pytest.raises(ValueError):
        validate_control({'left_arm_joint_state': {'position': [float('nan')] * 6}}, expected)


@pytest.mark.parametrize('field', ['points', 'query_points', 'valid_pixel_count', 'depth'])
def test_no_depth_derived_fields_accepted(field):
    value = deepcopy(response())
    value['camera_calibration']['cam_head'][field] = []
    with pytest.raises(observation.BoundaryError): observation.validate(value, wire=True)


def test_robot_model_rejects_extra_fields_and_score_never_enters_model_text():
    value = deepcopy(response())
    value['robot_model']['left_arm']['object_mass'] = 1
    with pytest.raises(observation.BoundaryError): observation.validate(value, wire=True)
    value = deepcopy(response())
    value['peak_height_m'] = 1.
    with pytest.raises(observation.BoundaryError): observation.model_text(value)
    value = deepcopy(response())
    value['images']['cam_head_depth'] = 'depth.png'
    with pytest.raises(observation.BoundaryError): observation.validate(value, wire=True)


@pytest.mark.parametrize('position,velocity,reason', [
    ([1e6,1e6], [0,0], 'joint_limit_rejected'),
    ([.02,.03], [0,0], 'joint_limit_rejected'),
    ([.02,.02], [1,1], 'velocity_command_rejected'),
])
def test_direct_joint_act_cannot_bypass_gripper_limits(position, velocity, reason):
    from types import SimpleNamespace
    from robotower.control import SpatialControl
    from robotower.motion_limits import MotionRejected
    control = deepcopy(response()['control_template'])
    control['left_ee_joint_state'] = {'position':position, 'velocity':velocity}
    robot = SimpleNamespace(gripper_name='left_ee', gripper_scale=[0,.04], gripper_move={'mimic':['g',1,0]})
    spatial = SpatialControl.__new__(SpatialControl)
    spatial.robots = {'left_arm':robot}
    spatial.manager = SimpleNamespace(process_name=lambda name:name+'_joint_state')
    spatial.control = lambda: response()['control_template']
    # No environment/feedback exists: invalid gripper requests must stop before it.
    with pytest.raises(MotionRejected) as error:
        spatial._execute({'op':'act','control':control})
    assert error.value.reason == reason
