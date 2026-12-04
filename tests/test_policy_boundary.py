"""Exercise the model-facing boundary, not physical task success."""
from copy import deepcopy
import json
import pytest
from test_session import PhysicsFixture
from agentbenchmark.observation import model_text
from agentbenchmark.native_policy import check_state,audit_surface,model_tool_surface
from agentbenchmark.policy_visual import validate_content,VisualSession
from agentbenchmark.dynamic_registry import NAMES
from agentbenchmark.observation import calibration
from agentbenchmark.policy_prompt import native_tool,native_action_schema,START_TASKS


def public_packet(task,event):
    packet=PhysicsFixture('tower',100).observe(event)
    packet['calibration']=calibration(task,100)
    return packet


def test_model_receives_only_three_channel_rgb(tmp_path):
    from PIL import Image
    from robotower.observation_base import CAMERAS

    packet = public_packet('tower', 'ready')
    visual = VisualSession(tmp_path / 'visual', tmp_path, 'tower')
    for camera in CAMERAS:
        path = tmp_path / f'call_00000_{camera}.png'
        Image.new('RGB', (640, 480)).save(path)
        packet['images'][camera] = str(path)
    first_camera = packet['images'][CAMERAS[0]]
    Image.new('RGBA', (640, 480)).save(first_camera)
    with pytest.raises(ValueError):
        visual.observation(packet)
    assert visual.history.latest == -1
    Image.new('RGB', (640, 480)).save(first_camera)
    visual.observation(packet)
    assert visual.history.latest == 0

@pytest.mark.parametrize('task',NAMES)
@pytest.mark.parametrize('path,key,value',[
    ((),'object_poses',{}),((),'contacts',[]),((),'score',1),((),'depth',[]),
    ((),'segmentation',[]),(('state',),'object_poses',{}),(('state',),'score',1),
    (('control_template',),'object_targets',{}),
    (('calibration','task'),'hidden_physics',{}),
])
def test_model_text_rejects_hidden_fields(task,path,key,value):
    packet=public_packet(task,'ready')
    target=packet
    for part in path:target=target[part]
    target[key]=value
    with pytest.raises(ValueError):model_text(packet,task,100)

@pytest.mark.parametrize('task',NAMES)
@pytest.mark.parametrize('command,status',[({'op':'observe'},'budget_exhausted'),({'op':'submit','reason':'done'},'submitted'),({'op':'teleport'},'budget_exhausted')])
def test_last_request_and_early_terminal_are_distinguished(task,command,status):
    packet=public_packet(task,'result')
    if task=='push' and command['op']=='submit':
        status='budget_exhausted'
    packet['state'].update(interactions=100,remaining_budget=0,status=status)
    check_state(packet,task,100,command)
    packet['state'].update(interactions=99,remaining_budget=1)
    if command['op']=='submit' and task=='push':
        packet['state']['status']='running'
        check_state(packet,task,99,command)
    elif command['op']=='submit':check_state(packet,task,99,command)
    else:
        with pytest.raises(ValueError):check_state(packet,task,99,command)


@pytest.mark.parametrize('task',NAMES)
def test_native_model_cannot_gain_file_or_other_tools(task):
    body={'model':'gpt-6.1-terra','reasoning':{'effort':'high'},'tools':[
        {'type':'namespace','name':'functions','tools':[{'name':'exec','description':'Local arithmetic only'}]},
        {'type':'namespace','name':'robot_control','tools':[{'type':'function','name':'robot',
          'description':native_tool(task)['tools'][0]['description'],'parameters':native_action_schema(task)}]}]}
    audit_surface(body,task)
    inline = {k:v for k,v in body.items() if k!='tools'}
    inline['input'] = [{'type':'additional_tools','role':'developer','tools':body['tools']}]
    assert model_tool_surface(inline,task)==inline
    for name in ('exec_command','view_image','read_mcp_resource','robot_control__robot'):
        mutated=deepcopy(body);mutated['tools'][0]['tools'][0]['description']+='\n### `'+name+'`'
        with pytest.raises(ValueError):audit_surface(mutated,task)
    mutated=deepcopy(body)
    mutated['tools'][1]['tools'][0]['parameters']['properties']['path']={'type':'string'}
    with pytest.raises(ValueError):audit_surface(mutated,task)
    mutated=deepcopy(body)
    ops=mutated['tools'][1]['tools'][0]['parameters']['properties']['request']['properties']['op']['enum']
    assert ('start' in ops)==(task in START_TASKS)
    if task in START_TASKS:ops.remove('start')
    else:ops.append('start')
    with pytest.raises(ValueError):audit_surface(mutated,task)
