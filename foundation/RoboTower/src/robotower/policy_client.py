"""Fresh-episode Responses client. Explicit history, one tool, no automatic retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

from robotower.observation import validate, VERSION as OBSERVATION, CALIBRATION
from robotower.protocol import VERSION as PROTOCOL
from robotower.policy_prompt import SYSTEM, TOOL, PROMPT_VERSION
from robotower.policy_usage import validate_rates, usage_record, aggregate
from robotower.visual_session import VisualSession

MODELS = ('gpt-6-astra', 'gpt-6.1-sol', 'gpt-6.1-terra')


class ClientError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def check_config(config):
    required = {'model','reasoning_effort','max_output_tokens','base_url','robot_command','image_root'}
    optional = {'api_key_env','rates_per_million','robot_timeout_seconds','model_timeout_seconds'}
    if type(config) is not dict or not required <= config.keys() <= required | optional:
        raise ValueError('Unexpected or missing client configuration fields')
    if config['model'] not in MODELS or config['reasoning_effort'] not in ('low','medium','high','xhigh'):
        raise ValueError('Freeze a supported pilot model and reasoning setting')
    if type(config['max_output_tokens']) is not int or config['max_output_tokens'] < 1:
        raise ValueError('An explicit positive per-response output token limit is required')
    url = urlsplit(config['base_url'])
    if (not url.hostname or url.username or url.password or url.query or url.fragment
            or not (url.scheme == 'https' or (url.scheme == 'http' and url.hostname == '127.0.0.1'))):
        raise ValueError('Use a credential-free HTTPS base URL or localhost acceptance service')
    command = config['robot_command']
    if type(command) is not list or not command or any(type(s) is not str or not s for s in command):
        raise ValueError('robot_command must be an explicit argv array; no shell')
    if type(config['image_root']) is not str or not config['image_root']:
        raise ValueError('Declare the episode sensor directory')
    timeout = config.get('robot_timeout_seconds', 900)
    if type(timeout) not in (int,float) or not 0 < timeout <= 3600:
        raise ValueError('Invalid robot response timeout')
    timeout = config.get('model_timeout_seconds', 900)
    if type(timeout) not in (int,float) or not 0 < timeout <= 3600:
        raise ValueError('Invalid model response timeout')
    if type(config.get('api_key_env', 'ROBOTOWER_API_KEY')) is not str:
        raise ValueError('api_key_env must be an environment variable name')
    validate_rates(config.get('rates_per_million'))


def check_state(packet, step, command=None):
    validate(packet, wire=True)
    if 'request_delivery' in packet:
        # This client owns a fresh direct JSONL channel. A recovered response to
        # an earlier request cannot confirm the current tool's delivery.
        raise ClientError('ambiguous_robot_delivery')
    state = packet['state']
    if state.get('interactions') != step or state.get('remaining_budget') != 100-step:
        raise ValueError('Robot interaction counter or budget mismatch')
    if step == 0:
        expected = 'running'
        if packet['event'] != 'ready': raise ValueError('Initial ready packet required')
    else:
        if packet['event'] not in ('result','request_error'):
            raise ValueError('Expected a robot result')
        # Only a valid submit can terminate before the 100th request.
        from robotower.commands import validate_request
        submitted = False
        try:
            validate_request(command)
            submitted = command['op'] == 'submit'
        except (ValueError, KeyError, TypeError, OverflowError):
            pass
        expected = 'submitted' if submitted else ('budget_exhausted' if step == 100 else 'running')
    if state['status'] != expected:
        raise ValueError('Unexpected robot termination')


def run_client(config, output, *, api_key, robot_factory=None):
    """A trusted host supplies configuration. No code/files are exposed as tools."""
    check_config(config)
    if not api_key:
        raise ValueError('Model API credential is missing')
    import httpx
    from robotower.policy_io import RobotProcess
    robot_factory = robot_factory or RobotProcess
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)  # refuse restart before any subprocess/network
    models = output/'model'; models.mkdir()
    actions = output/'actions'; actions.mkdir()
    config = json.loads(json.dumps(config))
    config.setdefault('robot_timeout_seconds',900)
    config.setdefault('model_timeout_seconds',900)
    config.setdefault('api_key_env','ROBOTOWER_API_KEY')
    source = output/'client_source'; source.mkdir()
    hashes = {}
    for path in Path(__file__).parent.glob('*.py'):
        data = path.read_bytes(); (source/path.name).write_bytes(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    frozen = {'protocol':PROTOCOL,'observation':OBSERVATION,'config':config,
              'host_cwd':str(Path.cwd()),
              'prompt_version':PROMPT_VERSION,'task':CALIBRATION['task'],
              'system_prompt':SYSTEM,'tool':TOOL,'visual_history':'latest-and-recall-v1',
              'automatic_retries':False,'server_history':False,
              'source_sha256':hashes}
    save(output/'condition.json', frozen)
    state = {'status':'initializing','robot_interactions':0,'robot_requests_sent':0,
             'model_requests':0,'history_recalls':0,'successful_recalls':0,
             'pending_model':None,'pending_action':None,'stage':'initialization'}
    usage = []; history = []; seen_calls = set(); seen_responses = set()
    robot = None; gateway = None; client = None
    timings = {'initialization_seconds':None,'model_wall_seconds':0.,
               'robot_reply_seconds':0.,'history_recall_seconds':0.}
    started = time.perf_counter()
    def checkpoint(): save(output/'state.json', state)
    try:
        robot = robot_factory(config['robot_command'], output/'robot.stderr.log',
                              timeout=config.get('robot_timeout_seconds',900),
                              secret_env=config.get('api_key_env','ROBOTOWER_API_KEY'))
        ready = robot.receive()
        check_state(ready, 0)
        visual = VisualSession(output/'visual', config['image_root'])
        history.append({'role':'user','content':visual.observation(ready)})
        gateway = visual.transport(config['base_url'], timeout=config['model_timeout_seconds'])
        url = gateway.start() + '/responses'
        # Loopback must not traverse a user proxy; upstream proxy settings stay unchanged.
        client = httpx.Client(timeout=config['model_timeout_seconds']+30, follow_redirects=False, trust_env=False)
        timings['initialization_seconds'] = time.perf_counter()-started
        state['status'] = 'running'; checkpoint()
        while state['status'] == 'running':
            number = state['model_requests'] + 1
            stem = f'{number:04d}'
            body = {'model':config['model'],'instructions':SYSTEM,'input':history,
                    'tools':[TOOL],'parallel_tool_calls':False,'tool_choice':'auto',
                    'reasoning':{'effort':config['reasoning_effort']},
                    'max_output_tokens':config['max_output_tokens'], 'stream':False,
                    'store':False,'include':['reasoning.encrypted_content']}
            state.update(stage='model',pending_model=number,model_requests=number)
            usage.append(usage_record({}))
            save(models/(stem+'.intent.json'), {'request':number,'time_unix':time.time(),
                'model':config['model'],'robot_interactions':state['robot_interactions']})
            checkpoint(); tick = time.perf_counter()
            reply = None
            try:
                reply = client.post(url, json=body, headers={'Authorization':'Bearer '+api_key})
            finally:
                elapsed = time.perf_counter()-tick
                timings['model_wall_seconds'] += elapsed
                save(models/(stem+'.transport.json'), {'http_status':reply.status_code if reply is not None else None,
                                                      'seconds':elapsed})
            # Save body but never authentication/response headers.
            (models/(stem+'.response.json')).write_bytes(reply.content)
            reply.raise_for_status()
            response = reply.json()
            if type(response) is not dict:
                raise ValueError('Invalid model response envelope')
            usage[-1] = usage_record(response, config.get('rates_per_million'))
            save(models/(stem+'.usage.json'), usage[-1])
            state['pending_model'] = None; checkpoint()
            if response.get('status') != 'completed':
                raise ClientError('model_incomplete')
            identity = response.get('id')
            if type(identity) is not str or not identity or identity in seen_responses:
                raise ClientError('invalid_or_repeated_response_id')
            seen_responses.add(identity)
            outputs = response.get('output')
            if type(outputs) is not list or any(type(x) is not dict or x.get('type') not in
                                                ('reasoning','message','function_call') for x in outputs):
                raise ClientError('unexpected_model_output_type')
            calls = [x for x in outputs if x['type'] == 'function_call']
            if len(calls) != 1:
                raise ClientError('model_returned_without_tool' if not calls else 'multiple_tool_calls')
            call = calls[0]; call_id = call.get('call_id')
            if call.get('name') != 'robot' or type(call_id) is not str or not call_id or call_id in seen_calls:
                raise ClientError('unknown_or_repeated_tool_call')
            seen_calls.add(call_id)
            history.extend(outputs)  # includes reasoning and text exactly as returned
            try:
                args = json.loads(call['arguments'])
                command = args['request'] if type(args) is dict and set(args)=={'request'} else None
                json.dumps(command, allow_nan=False)
            except (ValueError, KeyError, TypeError):
                command = None
            # Malformed non-recall calls go to the normal invalid-request path once.
            # They still consume the protocol's one environment interaction.
            if type(command) is dict and 'history_step' in command:
                state['stage'] = 'recall'; state['history_recalls'] += 1
                tick = time.perf_counter()
                try:
                    content = visual.recall(command)
                    state['successful_recalls'] += 1
                except ValueError:
                    content = [{'type':'input_text','text':'{"read_only":true,"error":"invalid_history_lookup"}'}]
                elapsed = time.perf_counter()-tick
                timings['history_recall_seconds'] += elapsed
                save(actions/(stem+'.recall.json'), {'call_id':call_id,'request':command,'content':content,'seconds':elapsed})
            else:
                state['stage'] = 'robot'; state['pending_action'] = call_id
                intent = {'call_id':call_id,'request':command,'expected_interaction':state['robot_interactions']+1,
                          'time_unix':time.time()}
                save(actions/(stem+'.intent.json'), intent)
                state['robot_requests_sent'] += 1; checkpoint(); tick = time.perf_counter()
                try:
                    packet = robot.send(command)
                finally:
                    elapsed = time.perf_counter()-tick
                    timings['robot_reply_seconds'] += elapsed
                    save(actions/(stem+'.transport.json'), {'call_id':call_id,'seconds':elapsed})
                # Save the raw wire receipt before validating; researcher-only evidence.
                save(actions/(stem+'.receipt.json'), packet)
                check_state(packet, intent['expected_interaction'], command)
                content = visual.observation(packet)
                save(actions/(stem+'.delivery.json'), {'call_id':call_id,'seconds':time.perf_counter()-tick,
                     'status':'confirmed','interaction':intent['expected_interaction']})
                state.update(pending_action=None,robot_interactions=intent['expected_interaction'],
                             status=packet['state']['status'])
            history.append({'type':'function_call_output','call_id':call_id,'output':content})
            checkpoint()
        # Terminal reply is archived, but no further inference sees it or evaluator scores.
        state['stage'] = 'finished'
    except (Exception, KeyboardInterrupt) as error:
        state.update(status='interrupted', error_type=type(error).__name__,
                     stop_reason=getattr(error,'code',type(error).__name__))
        save(output/'error.json', {'stage':state['stage'],'error_type':type(error).__name__,
            'pending_model':state['pending_model'],'pending_action':state['pending_action'],
            'stop_reason':state['stop_reason']})
    finally:
        cleanup_errors = []
        for resource in (client,gateway,robot):
            if resource is None: continue
            try:
                closure = resource.close()
                if resource is robot:
                    save(output/'robot_process.json', closure)
                    if closure.get('returncode') not in (None,0) or closure.get('still_running'):
                        state.update(status='interrupted',error_type='RobotProcessNotCleanlyExited')
            except Exception as error:
                cleanup_errors.append(type(error).__name__)
        if cleanup_errors:
            state.update(status='interrupted',cleanup_errors=cleanup_errors)
        checkpoint()
        result = {**state,'usage':aggregate(usage),'timings':timings,
                  'cost_basis':'configured_estimate_not_a_bill' if config.get('rates_per_million') else 'unknown',
                  'wall_seconds':time.perf_counter()-started,'terminal_reply_sent_to_model':False}
        save(output/'result.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run one fresh RoboTower pilot policy (may call a paid model)')
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    check_config(config)
    key = os.environ.get(config.get('api_key_env','ROBOTOWER_API_KEY'))
    result = run_client(config,args.output,api_key=key)
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result['status'] in ('submitted','budget_exhausted') else 1


if __name__ == '__main__':
    raise SystemExit(main())
