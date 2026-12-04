"""One frozen instruction/tool surface for every pilot model; no build hints."""
from robotower.protocol import PROMPT_VERSION

SYSTEM = """Operate the two-arm robot using the objective, rules and materials in calibration.task. Use the three RGB views, proprioception and public camera, robot and table calibration. Send one request per robot tool call and inspect the returned views and feedback. The executed field reports command execution. Check the grasp or release using the images and proprioception. Each turn supplies the latest three views and retains earlier actions and text feedback. Retrieve past images by observation number and camera name. Each image shows the scene at acquisition time."""

TOOL = {
    'type': 'function', 'name': 'robot', 'strict': False,
    'description': '''Execute one robot request, then receive the current observation and feedback.
observe: current three-camera RGB and robot feedback, costs one interaction.
observe with history_step and camera: recall an archived image from this episode;
free of environment interactions and physics steps, available for the next model
turn. Example: {"request":{"op":"observe","history_step":0,"camera":"cam_head"}}.
move: arm=left_arm/right_arm, tcp=[x,y,z] metres in world coordinates; optional
orientation_wxyz (nonzero quaternion) OR tilt_degrees/yaw_degrees. Default orientation
points down; positive tilt leans toward +Y. gripper: arm, opening=0 fully closed,
opening=1 fully open. wait: optional physics_steps 1..250 (default 250).
act: complete control_template, optional physics_steps 1..250 (default 10);
joint and gripper constraints are provided in the observation.
submit: nonempty reason. move may execute up to 1000 ticks, gripper 250 ticks.''',
    'parameters': {'type':'object', 'properties': {'request': {'type':'object',
        'properties': {
            'op': {'type':'string', 'enum':['observe','move','gripper','wait','act','submit']},
            'arm': {'type':'string','enum':['left_arm','right_arm']},
            'tcp': {'type':'array','items':{'type':'number'},'minItems':3,'maxItems':3},
            'orientation_wxyz': {'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},
            'tilt_degrees': {'type':'number'}, 'yaw_degrees': {'type':'number'},
            'opening': {'type':'number','minimum':0,'maximum':1},
            'physics_steps': {'type':'integer','minimum':1,'maximum':250},
            'control': {'type':'object'}, 'reason': {'type':'string'},
            'history_step': {'type':'integer','minimum':0,'maximum':100},
            'camera': {'type':'string','enum':['cam_head','cam_left_wrist','cam_right_wrist']},
        }, 'required':['op'],'additionalProperties':False}},
        'required':['request'],'additionalProperties':False},
}
