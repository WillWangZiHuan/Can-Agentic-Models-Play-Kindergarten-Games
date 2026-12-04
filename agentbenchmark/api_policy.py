"""One serial Chat Completions policy, with fresh per-episode history."""
import base64
import json
from pathlib import Path
import time
from threading import Event, Lock, Thread

from .observation import model_text
from .policy_prompt import SYSTEM, native_tool
from robotower.observation_base import CAMERAS


def image_block(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Camera file outside episode directory")
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}}


def claude_request(model, options, history, assets, function):
    # Rebuild the common public transcript so earlier images are visible only via recall.
    # Adjacent public user updates (e.g. history lookups) form one Messages turn.
    turns = []
    for item in history[1:]:
        block = {'type': 'text', 'text': item['content']}
        if turns and turns[-1]['role'] == item['role']:
            turns[-1]['content'].append(block)
        else:
            turns.append({'role': item['role'], 'content': [block]})
    current = turns[-1]['content']
    current[-1]['cache_control'] = {'type': 'ephemeral'}
    for item in assets:
        if item['type'] == 'text':
            current.append(item)
        else:
            prefix = 'data:image/png;base64,'
            url = item['image_url']['url']
            if not url.startswith(prefix):
                raise ValueError('Expected a PNG sensor image')
            current.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                                       'data': url[len(prefix):]}})
    return {**options, 'model': model, 'system': history[0]['content'], 'messages': turns,
            'tools': [{'name': function['name'], 'description': function['description'],
                       'input_schema': function['parameters']}],
            'tool_choice': {'type': 'auto', 'disable_parallel_tool_use': True}}


def robot_command(reply):
    # A completed response without one well-formed command costs a decision.
    choices = reply['choices']
    if len(choices) != 1:
        raise ValueError('Expected one API completion')
    message = choices[0]['message']
    calls = message.get('tool_calls') or []
    if len(calls) == 1 and calls[0]['function']['name'] == 'robot':
        try:
            arguments = json.loads(calls[0]['function']['arguments'])
            if isinstance(arguments, dict) and set(arguments) == {'request'}:
                request = arguments['request']
                json.dumps(request, allow_nan=False)
                return request
        except (TypeError, ValueError):
            pass
    return None


def receive_completion(client, request, streaming, recorded=None, receipt_clock=None):
    """Timestamp the complete upstream response before decoding action arguments."""
    if not streaming:
        response = client.send(request)
        received = receipt_clock() if receipt_clock else time.monotonic_ns()
        if recorded is not None:
            recorded.append(response.content)
        response.raise_for_status()
        return received, response.json()
    response = client.send(request, stream=True)
    try:
        response.raise_for_status()
        data = []
        events = recorded if recorded is not None else []
        for line in response.iter_lines():
            if line.startswith('data:'):
                data.append(line[5:].lstrip(' '))
            elif not line and data:
                payload = '\n'.join(data)
                data.clear()
                if payload == '[DONE]':
                    received = receipt_clock() if receipt_clock else time.monotonic_ns()
                    break
                events.append(payload)
        else:
            raise ValueError('API stream ended before [DONE]')
    finally:
        response.close()
    calls = {}
    for payload in events:
        chunk = json.loads(payload)
        if 'error' in chunk:
            raise ValueError('Upstream error in API stream')
        for choice in chunk['choices']:
            if choice['index'] != 0:
                raise ValueError('Expected one API completion')
            for part in choice['delta'].get('tool_calls') or []:
                function = calls.setdefault(part['index'], {'name': '', 'arguments': ''})
                for key in function:
                    function[key] += part.get('function', {}).get(key) or ''
    message = {'tool_calls': [{'function': f} for f in calls.values()]}
    return received, {'choices': [{'message': message}]}


def overlapped_completion(client, request, recorded, robot, seq, deadline):
    """Write monotonic lower bounds to the native process while the synchronous API call waits."""
    ready, finished = Event(), Event()
    lock = Lock()
    errors = []
    sent = None

    def progress():
        ready.wait()
        try:
            while not finished.wait(1):
                with lock:
                    if finished.is_set():
                        break
                    through = time.monotonic_ns()
                if hasattr(robot, 'advance_clock'):
                    robot.advance_clock(seq, sent, through)
                else:
                    robot.process.stdin.write(f'clock-progress {seq} {sent} {through}\n'.encode())
                    robot.process.stdin.flush()
                if through - sent >= deadline * 4_000_000:
                    break
        except Exception as exc:
            errors.append(exc)

    def received_now():
        # Sample and close under the same lock as progress. Never hold it during pipe I/O.
        with lock:
            stamp = time.monotonic_ns()
            finished.set()
            return stamp

    thread = Thread(target=progress, daemon=True)
    thread.start()
    sent = time.monotonic_ns()
    ready.set()
    try:
        received, reply = receive_completion(client, request, False, recorded, received_now)
    except Exception as error:
        error.api_sent_ns = sent
        raise
    finally:
        finished.set()
        thread.join()
    if errors:
        errors[0].api_sent_ns = sent
        raise errors[0]
    return sent, received, reply


def play(client, robot, task, model, options, root, deadline, calls_log, streaming=False, trace_dir=None,
         experience=None, preserve_tool_history=False, anthropic=False, budget=100, overlap_clock=False,
         first_public_turn=None, decision_prefix=None):
    if anthropic and (streaming or preserve_tool_history):
        raise ValueError('Claude uses full Messages responses and the public action transcript')
    if preserve_tool_history and streaming:
        raise ValueError('Native tool history requires full, non-streaming replies')
    tool = native_tool(task)['tools'][0]
    function = {'name': 'robot', 'parameters': tool['inputSchema'],
                'description': tool['description'].replace(' and physics steps', '')}
    tool_choice = 'auto' if preserve_tool_history else {'type': 'function', 'function': {'name': 'robot'}}
    messages = [{'role': 'system', 'content': SYSTEM}]
    frames = {}
    packet = robot.receive() if decision_prefix is None else None
    current_images = []
    recall_images = []
    seq = 0
    recalls = 0
    first_head = last_head = None
    current_head = None
    last_command = None
    response_models = set()
    if decision_prefix is not None:
        # The archived public request already contains the observation at the fork.
        messages = list(decision_prefix['messages'])
        frames = decision_prefix['frames']
        seq = decision_prefix['previous_calls']
        recalls = decision_prefix['previous_recalls']
        current_images = decision_prefix['images']
        recall_images = decision_prefix['recalled_images']
        first_head = frames[0]['cam_head']
        current_head = frames[decision_prefix['current_step']]['cam_head']
    while True:
        if packet is not None and packet['event'] != 'history_lookup':
            public = json.loads(model_text(packet, task, budget))
            if packet['state']['status'] != 'running':
                return dict(first_head=first_head, last_head=last_head, last_command=last_command,
                            recalls=recalls, environment_requests=packet['state']['interactions'],
                            response_models=sorted(response_models))
            step = packet['state']['interactions']
            frames[step] = packet['images']
            cutoff = 'The episode ends on submission or when the interaction budget runs out. ' if deadline is None else f'The deadline is physics step {deadline}. '
            public['calibration']['task']['physics'] = (
                'Each physics step lasts 0.004 s. ' + cutoff +
                'In paused mode, decisions advance zero steps. In running mode, physics advances by the client API round-trip time before the next command takes effect.')
            messages.append({'role': 'user', 'content': json.dumps(public, ensure_ascii=False)})
            current_images = []
            current_head = frames[step]['cam_head']
            first_head = first_head or current_head
            for camera in CAMERAS:
                current_images.extend([{'type': 'text', 'text': camera}, image_block(frames[step][camera], root)])
        assets = current_images + recall_images
        if seq == 0 and experience is not None:
            assets += experience
        if seq == 0 and first_public_turn is not None:
            messages.extend(first_public_turn(client, messages, assets))
        prompt = [*messages, {'role': 'user', 'content': assets}]
        if anthropic:
            endpoint = 'messages'
            payload = claude_request(model, options, messages, assets, function)
        else:
            endpoint = 'chat/completions'
            payload = {**options, 'model': model, 'messages': prompt, 'stream': streaming,
                       'tools': [{'type': 'function', 'function': function}],
                       'tool_choice': tool_choice}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        request = client.build_request('POST', endpoint, content=body)
        seq += 1
        recorded = None
        if trace_dir is not None:
            prefix = f"{seq:05d}"
            (trace_dir / "payloads" / f"{prefix}-request.json").write_bytes(body)
            recorded = []
        sent = time.monotonic_ns()
        try:
            if overlap_clock:
                sent, received, reply = overlapped_completion(client, request, recorded, robot, seq, deadline)
            else:
                received, reply = receive_completion(client, request, streaming, recorded)
        except Exception as error:
            calls_log.write(json.dumps({'call_id': seq, 'sent_ns': getattr(error, 'api_sent_ns', sent), 'failed_ns': time.monotonic_ns(),
                                        'failure': type(error).__name__,
                                        'http_status': getattr(getattr(error, 'response', None), 'status_code', None)}) + '\n')
            calls_log.flush()
            raise
        finally:
            if recorded:
                if streaming:
                    # Preserve all completed data events, including usage and text deltas.
                    (trace_dir / "responses" / f"{prefix}-events.json").write_text(json.dumps(recorded, ensure_ascii=False))
                else:
                    (trace_dir / "responses" / f"{prefix}-response.bin").write_bytes(recorded[0])
        receipt = {'call_id': seq, 'sent_ns': sent, 'received_ns': received}
        calls_log.write(json.dumps(receipt) + '\n')
        calls_log.flush()
        if reply.get('model'):
            response_models.add(reply['model'])
        if anthropic:
            if reply.get('model') != model or reply.get('type') != 'message':
                raise ValueError('Unexpected Claude response model or message type')
            tools = [block for block in reply['content'] if block['type'] == 'tool_use']
            command = None
            if len(tools) == 1 and tools[0]['name'] == 'robot':
                arguments = tools[0]['input']
                if isinstance(arguments, dict) and set(arguments) == {'request'}:
                    command = arguments['request']
        else:
            command = robot_command(reply)
        calls = []
        if preserve_tool_history:
            message = reply['choices'][0]['message']
            assistant = {key: message[key] for key in ('content', 'reasoning_content') if key in message}
            calls = message.get('tool_calls') or []
            if calls:
                assistant['tool_calls'] = [{key: call[key] for key in ('id', 'type', 'function')}
                                           for call in calls]
            messages.append({'role': 'assistant', **assistant})
        else:
            messages.append({'role': 'assistant', 'content': json.dumps(command, ensure_ascii=False)})
        recall = False
        invalid_recall = False
        if isinstance(command, dict) and command.get('op') == 'observe' and 'history_step' in command:
            step, camera = command['history_step'], command.get('camera')
            if (recalls < 6 and set(command) == {'op', 'history_step', 'camera'} and type(step) is int
                    and isinstance(camera, str) and camera in frames.get(step, {})):
                recalls += 1
                recall = True
            else:
                invalid_recall = True
                command = None
        if not recall:
            last_head, last_command = current_head, command
        packet = robot.send({'receipt': receipt, 'command': command})
        for call in calls:
            messages.append({'role': 'tool', 'tool_call_id': call['id'],
                             'content': 'The next message contains the images and environment feedback.'})
        if invalid_recall:
            messages.append({'role': 'user', 'content': 'The observation or camera is invalid, or all six single-image lookups have been used.'})
        recall_images = []
        if packet['event'] == 'history_lookup':
            label = f'Observation {step}, camera {camera}'
            recall_images = [{'type': 'text', 'text': label}, image_block(frames[step][camera], root)]
            messages.append({'role': 'user', 'content': label})
