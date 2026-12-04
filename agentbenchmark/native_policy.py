"""Isolated Terra dialogue: one robot tool, public RGB, bounded visual history."""
import argparse,asyncio,base64,hashlib,json,os,re,sys,time,tomllib
from pathlib import Path
from copy import deepcopy
from .policy_prompt import SYSTEM,INSTRUCTION,VERSION,native_action_schema,native_tool
from .policy_visual import VisualSession
from .visual_transport import VERSION as TRANSPORT_VERSION
from .observation import validate
from robotower.policy_io import RobotProcess
from robotower.policy_client import save
from robotower.commands import validate_request

MODEL='gpt-6.1-terra'
BINARY = Path(os.environ['ROBOT_POLICY_CLIENT']) if 'ROBOT_POLICY_CLIENT' in os.environ else None
BINARY_SHA='39acf979729dd290f9a24ee38b2914e036c91b65952872e28ae2a6b88a7db7c1'

def append(path,value):
    with path.open('a') as stream:stream.write(json.dumps({'wall_unix':time.time(),**value},ensure_ascii=False)+'\n')

def check_state(packet,task,step,command=None):
    validate(packet,task,100)
    expected='running'
    if step:
        submitted=False
        try:validate_request(command);submitted=command['op']=='submit' and task!='push'
        except (ValueError,KeyError,TypeError,OverflowError):pass
        expected='submitted' if submitted else ('budget_exhausted' if step==100 else 'running')
    if packet['state']['interactions']!=step or packet['state']['remaining_budget']!=100-step or packet['state']['status']!=expected:
        raise ValueError('Budget or terminal state mismatch')
    if (step==0)!=(packet['event']=='ready'):raise ValueError('Invalid initial observation')


def audit_surface(body,task):
    if body.get('model')!=MODEL or body.get('reasoning',{}).get('effort')!='high':
        raise ValueError('Model condition changed')
    declared=list(body.get('tools',[]))
    for item in body.get('input',[]):
        if item.get('type')=='additional_tools':declared.extend(item['tools'])
    by_name={item.get('name'):item for item in declared}
    if len(by_name)!=len(declared) or set(by_name) not in ({'robot_control'},{'robot_control','functions'}):
        raise ValueError('Unexpected native tool namespace')
    if any(item.get('type')!='namespace' for item in declared):
        raise ValueError('Expected tool namespaces')
    for tool in by_name.get('functions',{}).get('tools',[]):
        if tool.get('name') not in {'exec','wait','request_user_input','request_user_input_async'}:
            raise ValueError('Unexpected helper tool')
        if tool['name']=='exec' and re.findall(r'^### `([^`]+)`',tool['description'],re.M):
            raise ValueError('No nested environmental tools are allowed')
    functions=by_name['robot_control'].get('tools',[])
    if len(functions)!=1 or functions[0].get('name')!='robot':
        raise ValueError('Only the robot tool is allowed')
    tool=functions[0]
    if tool.get('type')!='function' or tool.get('parameters')!=native_action_schema(task):
        raise ValueError('Robot action schema changed')
    if tool.get('description')!=native_tool(task)['tools'][0]['description']:
        raise ValueError('Robot tool instructions changed')


def native_content(raw):
    """Return multimodal tool content directly; policy code never handles base64."""
    return [{'type':'inputText','text':block['text']} if block['type']=='text' else
            {'type':'inputImage','imageUrl':'data:image/png;base64,'+block['data']}
            for block in raw['content']]


def model_tool_surface(body,task):
    # Terra transmits tools as an input item. Other clients can also use a
    # top-level declaration, including a desktop-only user-input function.
    if 'tools' in body:
        tools = [item for item in body['tools']
                 if (item.get('type'),item.get('name')) != ('function','request_user_input')]
        body = {**body,'tools':tools}
    audit_surface(body,task)
    return body


def configuration(model):
    settings = {'model': model, 'model_reasoning_effort': 'high',
                'forced_login_method': 'chatgpt', 'agents.enabled': False,
                'model_auto_compact_token_limit': 240000,
                'features.code_mode.enabled': True,
                'features.code_mode.excluded_tool_namespaces': ['functions','collaboration','clock'],
                'features.code_mode.direct_only_tool_namespaces': ['robot_control'],
                'features.code_mode_host': False, 'project_doc_max_bytes': 0,
                'skills.bundled.enabled': False, 'skills.include_instructions': False,
                'include_permissions_instructions': False, 'include_apps_instructions': False,
                'include_collaboration_mode_instructions': False, 'include_environment_context': False,
                'include_environment_context_time': False,
                'memories.use_memories': False, 'memories.generate_memories': False,
                'web_search': 'disabled', 'mcp_servers': {}}
    for key in ('apps', 'plugins', 'shell_tool', 'browser_use', 'computer_use', 'view_image',
                'multi_agent', 'image_generation', 'goals', 'hooks', 'skill_search',
                'sleep_tool', 'enable_request_compression'):
        settings['features.' + key] = False
    config_path = Path(os.environ.get('CODEX_HOME', Path.home() / '.codex')) / 'config.toml'
    if config_path.is_file():
        with config_path.open('rb') as config_file:
            installed = tomllib.load(config_file).get('mcp_servers', {})
        for name in installed:
            config_key = name if re.fullmatch(r'[A-Za-z0-9_-]+', name) else json.dumps(name)
            settings['mcp_servers.' + config_key + '.enabled'] = False
    return settings


class Native:
    def __init__(self, process, output):
        self.process, self.output = process, output
        self.next_id = 0
        self.pending = {}
        self.events = asyncio.Queue()
        self.reader = asyncio.create_task(self.read())

    async def read(self):
        while line := await self.process.stdout.readline():
            value = json.loads(line)
            # Account responses stay in process memory; do not log auth metadata.
            if 'method' not in value and 'id' in value:
                future = self.pending.pop(value['id'], None)
                if future and not future.done():
                    future.set_result(value)
            else:
                if self.output and not value.get('method', '').startswith('account/'):
                    append(self.output / 'native_events.jsonl', value)
                await self.events.put(value)
        for future in self.pending.values():
            if not future.done():
                future.set_exception(RuntimeError('Native app-server exited'))
        await self.events.put({'method': 'driver/nativeExited'})

    async def send(self, value):
        self.process.stdin.write((json.dumps(value) + '\n').encode())
        await self.process.stdin.drain()

    async def rpc(self, method, params, timeout=120):
        self.next_id += 1
        identifier = self.next_id
        future = asyncio.get_running_loop().create_future()
        self.pending[identifier] = future
        await self.send({'id': identifier, 'method': method, 'params': params})
        response = await asyncio.wait_for(future, timeout)
        if 'error' in response:
            raise RuntimeError(f'Native {method} failed: {response["error"].get("code")}')
        return response['result']

    async def close(self):
        if self.process.returncode is None:
            self.process.terminate()
            await asyncio.wait_for(self.process.wait(), 15)
        await self.reader


async def run(config,output,*,robot_factory=RobotProcess,test_upstream=None):
    """The host chooses all paths; Terra receives no filesystem or execution environment."""
    task=config['task'];tool=native_tool(task)
    experience = config.get('experience')
    instruction, review_images = INSTRUCTION, []
    if experience is not None:
        from .experience_protocol import LOOKUPS, attach_review, packet
        if task != 'curling':
            raise ValueError('Only the curling pilot is configured')
        instruction, review_images = packet(experience)
    seed=config['seed']
    if type(seed) is not int or seed<0:raise ValueError('Nonnegative integer seed required')
    if BINARY is None or not BINARY.is_file():
        raise ValueError('Set ROBOT_POLICY_CLIENT to the pinned Codex 0.166.0 executable')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    workspace=output/'empty_workspace';workspace.mkdir()
    (output/'actions').mkdir()
    if hashlib.sha256(BINARY.read_bytes()).hexdigest()!=BINARY_SHA:
        raise ValueError('Codex binary differs from accepted version')
    state={'status':'initializing','task':task,'seed':seed,'model':MODEL,'robot_interactions':0,
           'history_recalls':0,'pending_action':None}
    save(output/'state.json',state)
    robot=native=gateway=None;stderr=None
    started=time.monotonic()
    try:
        queue_wait=config.get('gpu_wait_seconds',0)
        robot=robot_factory(config['robot_command'],output/'robot.stderr.log',timeout=7200+queue_wait*(2 if config.get('extra_gpu_lock') else 1))
        ready=await asyncio.to_thread(robot.receive);check_state(ready,task,0)
        if queue_wait:
            robot.timeout=7200
        visual=VisualSession(output/'visual',config['image_root'],task)
        initial=visual.observation(ready)
        project=visual.history.project
        review_sent = False
        def checked_project(body):
            nonlocal review_sent
            body = model_tool_surface(body,task)
            inputs=[]; excluded=[]
            for item in body.get('input',[]):
                if item.get('type')=='message' and item.get('role') in ('user','developer'):
                    blocks=item.get('content',[])
                    texts=[b.get('text','') for b in blocks if b.get('type')=='input_text']
                    if item['role']=='user' and len(blocks)==1 and texts and texts[0].startswith('# AGENTS.md instructions\n'):
                        # Host coding preferences are not part of the robot experiment.
                        excluded.append(hashlib.sha256(texts[0].encode()).hexdigest())
                        continue
                    if item['role']=='developer' and texts!=[SYSTEM]:
                        raise ValueError('Unexpected host instructions in model input')
                    if item['role']=='user' and (not texts or texts[0]!=instruction):
                        raise ValueError('Unexpected researcher input in model history')
                inputs.append(item)
            projected,report,ticket=project({**body,'input':inputs})
            if experience is not None:
                with visual.history.lock:
                    shown = review_images if not review_sent else []
                    review_sent = True
                projected = attach_review(projected, shown)
                report['images_after'] += len(shown)
                report['practice_images_sha256'] = [img['sha256'] for img in shown]
            report['excluded_host_instructions_sha256']=excluded
            return projected,report,ticket
        visual.history.project=checked_project
        gateway=visual.transport(test_upstream or 'https://chatgpt.com/backend-api/codex')
        url=gateway.start()
        settings=configuration(MODEL)
        settings['model_auto_compact_token_limit']=1000000000
        settings['model_provider']='sensor_proxy'
        for k,v in {'name':'Sensor-only visual history','base_url':url,'wire_api':'responses',
                    'requires_openai_auth':not bool(test_upstream),'supports_websockets':False,
                    'request_max_retries':0,'stream_max_retries':0}.items():
            settings['model_providers.sensor_proxy.'+k]=v
        if test_upstream:
            settings.pop('forced_login_method')
            settings['model_providers.sensor_proxy.env_key']='AGENTBENCHMARK_DUMMY_KEY'
        save(output/'condition.json',{'model':MODEL,'reasoning_effort':'high','task':task,'seed':seed,'budget':100,
            **({'curling_stroke_mode':ready['calibration']['task']['curling_stroke_mode']} if task=='curling' else {}),
            'prompt_version':VERSION,'system':SYSTEM,'instruction':instruction,'tool':tool,
            **({'experience':experience} if experience is not None else {}),
            'backend':'synthetic' if test_upstream else 'Codex ChatGPT subscription',
            'visual_history':'latest-and-recall-v1','visual_transport':TRANSPORT_VERSION,'ICL':bool(experience and experience['sources']),'automatic_retries':False,
            'automatic_compaction':False,'host_coding_instructions_excluded':True,'binary_sha256':BINARY_SHA,'settings':settings})
        source=output/'client_source';source.mkdir()
        for package in (Path(__file__).parent,Path(__file__).resolve().parents[1]/'foundation/RoboTower/src/robotower'):
            destination=source/package.name;destination.mkdir()
            for path in package.glob('*.py'):(destination/path.name).write_bytes(path.read_bytes())
        scripts=source/'scripts';scripts.mkdir()
        for name in ('run_terra_policy.py','remote_robot.py','stream_native.py','audit_policy_information.py'):
            (scripts/name).write_bytes((Path(__file__).resolve().parents[1]/'scripts'/name).read_bytes())
        save(output/'client_source_sha256.json',{
            str(path.relative_to(source)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(source.rglob('*.py'))})
        command=[str(BINARY),'--no-daemon','app-server','--stdio']
        for k,v in settings.items():command.extend(['-c',k+'='+json.dumps(v)])
        environment={k:os.environ[k] for k in ('HOME','PATH','TMPDIR','USER','LANG') if k in os.environ}
        environment['CODEX_ROLLOUT_TRACE_ROOT']=str(output/'native_trace')
        if test_upstream:environment['AGENTBENCHMARK_DUMMY_KEY']='local-synthetic-only'
        stderr=(output/'native_stderr.log').open('ab')
        process=await asyncio.create_subprocess_exec(*command,stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,stderr=stderr,env=environment,start_new_session=True,limit=32*1024*1024)
        native=Native(process,output)
        await native.rpc('initialize',{'clientInfo':{'name':'agentbenchmark_sensor_policy','version':'1'},
                                      'capabilities':{'experimentalApi':True}})
        await native.send({'method':'initialized','params':{}})
        if not test_upstream:
            account=await native.rpc('account/read',{'refreshToken':False})
            if (account.get('account') or {}).get('type')!='chatgpt':raise ValueError('ChatGPT login required')
            save(output/'authentication_check.json',{'type':'chatgpt','credentials_saved':False})
        thread=await native.rpc('thread/start',{'model':MODEL,'modelProvider':'sensor_proxy',
            'cwd':str(workspace),'approvalPolicy':'never','sandbox':'read-only',
            'baseInstructions':SYSTEM,'developerInstructions':'','runtimeWorkspaceRoots':[],
            'environments':[],'selectedCapabilityRoots':[],'dynamicTools':[tool],'ephemeral':True})
        state['thread_id']=thread['thread']['id']
        status=await native.rpc('mcpServerStatus/list',{'threadId':state['thread_id']})
        save(output/'mcp_status.json',{'servers':[{'name':row.get('name'),'tool_names':list(row.get('tools',{}))} for row in status['data']]})
        if status.get('nextCursor') or any(row.get('tools') or row.get('resources') or row.get('resourceTemplates') for row in status['data']):
            raise ValueError('Unexpected active MCP capabilities')
        inputs=[{'type':'text','text':instruction}]
        for block in initial['content']:
            inputs.append({'type':'text','text':block['text']} if block['type']=='text' else
                          {'type':'image','url':'data:image/png;base64,'+block['data']})
        save(output/'initial_input.json',inputs)
        await native.rpc('turn/start',{'threadId':state['thread_id'],
            'environments':[],'runtimeWorkspaceRoots':[],'input':inputs})
        state['status']='running';save(output/'state.json',state)
        while state['status']=='running':
            event=await native.events.get();method=event.get('method');params=event.get('params',{})
            if method=='item/tool/call':
                if params.get('namespace')!='robot_control' or params.get('tool')!='robot':
                    raise ValueError('Unexpected dynamic tool')
                call=params['callId']
                if not re.fullmatch(r'[A-Za-z0-9_-]+',call):raise ValueError('Invalid call id')
                stem=output/'actions'/call
                if stem.with_suffix('.intent.json').exists() or stem.with_suffix('.recall.json').exists():
                    raise ValueError('Repeated tool call; never replay')
                arguments=params.get('arguments')
                request=arguments.get('request') if type(arguments)is dict and set(arguments)=={'request'} else None
                if (type(request)is dict and 'history_step' in request
                        and (experience is None or state['history_recalls'] < LOOKUPS)):
                    state['history_recalls']+=1
                    try:
                        raw=visual.recall(request)
                    except ValueError:raw={'content':[{'type':'text','text':'{"read_only":true,"error":"invalid_history_lookup"}'}]}
                    save(stem.with_suffix('.recall.json'),{'request':request,'result':raw})
                else:
                    state['pending_action']=call
                    save(stem.with_suffix('.intent.json'),{'request':request,'expected_interaction':state['robot_interactions']+1})
                    save(output/'state.json',state)
                    packet=await asyncio.to_thread(robot.send,request)
                    save(stem.with_suffix('.receipt.json'),packet)
                    check_state(packet,task,state['robot_interactions']+1,request)
                    raw=visual.observation(packet)
                    state.update(pending_action=None,robot_interactions=packet['state']['interactions'],status=packet['state']['status'])
                    save(stem.with_suffix('.delivery.json'),{'confirmed':True,'interaction':state['robot_interactions']})
                save(output/'state.json',state)
                print(json.dumps({'task':task,'op':request.get('op') if type(request)is dict else None,**state}),flush=True)
                if state['status']!='running':break
                await native.send({'id':event['id'],'result':{'success':True,'contentItems':native_content(raw)}})
            elif method=='thread/tokenUsage/updated':append(output/'native_usage.jsonl',params)
            elif method=='turn/completed' and params.get('threadId')==state['thread_id']:
                state.update(status='interrupted',stop_reason=('native_turn_failed' if params['turn']['status']=='failed' else 'model_returned_without_submit'),native_status=params['turn']['status'])
            elif method=='driver/nativeExited':raise RuntimeError('Native model process exited')
            elif 'id'in event:
                await native.send({'id':event['id'],'error':{'code':-32000,'message':'Only autonomous robot interaction is available.'}})
    except (Exception,KeyboardInterrupt) as error:
        state.update(status='interrupted',error_type=type(error).__name__,stop_reason=str(error))
        save(output/'error.json',state)
    finally:
        if native:await native.close()
        if gateway:gateway.close()
        if robot:
            closed=await asyncio.to_thread(robot.close)
            save(output/'robot_process.json',closed)
            if closed.get('returncode')==75 and state['robot_interactions']==0 and gateway is None:
                state.update(status='not_started',stop_reason='gpu_lock_unavailable')
                save(output/'error.json',state)
        if stderr:stderr.close()
        state.update(wall_seconds=time.monotonic()-started,terminal_reply_sent_to_model=False)
        save(output/'state.json',state);save(output/'result.json',state)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=asyncio.run(run(json.loads(args.config.read_text()),args.output))
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result['status'] in ('submitted','budget_exhausted') else 1

if __name__=='__main__':raise SystemExit(main())
