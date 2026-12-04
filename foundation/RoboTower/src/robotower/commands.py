"""Validate complete joint-position commands before simulation."""
import math


def validate_request(request):
    """Reject policy syntax before invoking any controller or native code."""
    if type(request) is not dict or type(request.get('op')) is not str:
        raise ValueError('One command object with an op is required')
    op = request['op']
    fields = {
        'observe': ({'op'}, set()),
        'submit': ({'op', 'reason'}, set()),
        'wait': ({'op'}, {'physics_steps'}),
        'act': ({'op', 'control'}, {'physics_steps'}),
        'gripper': ({'op', 'arm', 'opening'}, set()),
        'move': ({'op', 'arm', 'tcp'}, {'orientation_wxyz', 'tilt_degrees', 'yaw_degrees'}),
    }
    if op not in fields:
        raise ValueError('Unknown operation')
    required, optional = fields[op]
    if not required <= request.keys() <= required | optional:
        raise ValueError('Invalid command fields')
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)
    if 'arm' in request and request['arm'] not in ('left_arm', 'right_arm'):
        raise ValueError('Invalid arm')
    if 'physics_steps' in request:
        steps = request['physics_steps']
        if type(steps) is not int or not 1 <= steps <= 250:
            raise ValueError('physics_steps must be 1..250')
    if op == 'submit' and (type(request['reason']) is not str or not request['reason'].strip()):
        raise ValueError('Submission needs a reason')
    if op == 'gripper' and (not number(request['opening']) or not 0 <= request['opening'] <= 1):
        raise ValueError('Invalid gripper opening')
    if op == 'move':
        for field, length in (('tcp', 3), ('orientation_wxyz', 4)):
            if field in request:
                value = request[field]
                if type(value) is not list or len(value) != length or not all(number(x) for x in value):
                    raise ValueError('Invalid Cartesian target')
        if 'orientation_wxyz' in request:
            norm = math.hypot(*request['orientation_wxyz'])
            if not math.isfinite(norm) or norm < 1e-6 or {'tilt_degrees', 'yaw_degrees'} & request.keys():
                raise ValueError('Use one nonzero orientation representation')
        if any(not number(request[k]) for k in ('tilt_degrees', 'yaw_degrees') if k in request):
            raise ValueError('Invalid orientation angle')
    if op == 'act':
        expected = {name + '_joint_state': {'position': [0.] * size}
                    for name, size in (('left_arm', 6), ('right_arm', 6), ('left_ee', 2), ('right_ee', 2))}
        validate_control(request['control'], expected)

def validate_control(control, expected):
    """Validate native joint-position commands before touching simulation."""
    if not isinstance(control, dict) or set(control) != set(expected):
        raise ValueError("control must contain every arm/gripper key from control_template")
    for key, reference in expected.items():
        values = control[key]
        if not isinstance(values, dict) or set(values) - {"position", "velocity"}:
            raise ValueError(f"Invalid fields for {key}")
        position = values.get("position")
        if not isinstance(position, list) or len(position) != len(reference["position"]):
            raise ValueError(f"Incorrect position dimensions for {key}")
        velocity = values.get("velocity", [0.0] * len(position))
        if not isinstance(velocity, list) or len(velocity) != len(position):
            raise ValueError(f"Incorrect velocity dimensions for {key}")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in position + velocity):
            raise ValueError("Joint commands must contain finite numbers")
