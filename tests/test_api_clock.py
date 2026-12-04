"""Exercise the v9 API, public robot session and clock without a GPU or provider."""
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agentbenchmark.api_clock import ApiClock, DecisionDeadline, verify_events
from agentbenchmark.api_policy import play
from agentbenchmark.session import Session
from test_session import PhysicsFixture

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_api_pairs.py'
spec = importlib.util.spec_from_file_location('api_pairs', SCRIPT)
pairs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pairs)


def envelope(call, start, end, command):
    return json.dumps({'receipt': {'call_id': call, 'sent_ns': start, 'received_ns': end},
                       'command': command})


class ClockFixture(PhysicsFixture):
    dt = .004

    def sim_step(self, render=False):
        pass

    def _after_step(self):
        self.physics_observer()

@pytest.mark.parametrize('mode,ticks', [('paused', [0, 0, 0]), ('running', [1, 0, 1])])
@pytest.mark.parametrize('anthropic', [False, True])
def test_three_round_trips_include_invalid_and_recall(tmp_path, monkeypatch, mode, ticks, anthropic):
    backend = ClockFixture('tower', 100)
    session = Session(backend, tmp_path, 'synthetic_fixture', lambda p: None)
    config = dict(mode=mode, deadline_steps=20)
    session.api_clock = ApiClock(**config)
    public = session.start()
    png = tmp_path / 'rgb.png'
    png.write_bytes(b'fixture')
    commands = iter([None, {'op': 'observe', 'history_step': 0, 'camera': 'cam_head'},
                     {'op': 'submit', 'reason': 'test'}])
    prompts = []

    def provider(request):
        body = json.loads(request.content)
        prompts.append(body['messages'])
        cmd = next(commands)
        if anthropic:
            assert request.url.path == '/v1/messages'
            assert body['tool_choice'] == {'type': 'auto', 'disable_parallel_tool_use': True}
            assert [t['name'] for t in body['tools']] == ['robot']
            assert not any(b['type'] == 'image' for m in body['messages'][:-1] for b in m['content'])
            blocks = [{'type': 'text', 'text': 'no action'}] if cmd is None else [
                {'type': 'tool_use', 'name': 'robot', 'input': {'request': cmd}}]
            return httpx.Response(200, json={'type': 'message', 'model': 'test-model', 'content': blocks})
        assert body['stream'] is False
        calls = [] if cmd is None else [{'function': {'name': 'robot', 'arguments': json.dumps({'request': cmd})}}]
        return httpx.Response(200, json={'choices': [{'message': {'tool_calls': calls}}]})

    def paths(packet):
        if 'images' in packet:
            packet['images'] = dict.fromkeys(packet['images'], str(png))
        return packet

    robot = SimpleNamespace(receive=lambda: paths(public),
                            send=lambda v: paths(session.request(json.dumps(v))))
    log = io.StringIO()
    stamps = iter([0, 1_000_000, 2_000_000, 4_000_000, 9_000_000, 11_000_000])
    from agentbenchmark import api_policy
    monkeypatch.setattr(api_policy, 'time', SimpleNamespace(monotonic_ns=lambda: next(stamps)))
    try:
        with httpx.Client(base_url='http://127.0.0.1/v1', transport=httpx.MockTransport(provider)) as client:
            play(client, robot, 'tower', 'test-model', {}, tmp_path, 20, log, anthropic=anthropic)
        assert session.completed and backend.episode.used == 2
        events = [v for s in (tmp_path / 'events.jsonl').read_text().splitlines()
                  if (v := json.loads(s))['event'] == 'api_clock']
        assert [e['applied_steps'] for e in events] == ticks
        assert events[0]['feedback']['error'] == 'invalid_request'
        assert len(prompts) == 3 and len(json.loads(log.getvalue().splitlines()[0])) == 3
        image_type = 'image' if anthropic else 'image_url'
        assert sum(b['type'] == image_type for b in prompts[-1][-1]['content']) == 4
        assert verify_events(config, events, sum(ticks), 'submitted')
        events[0]['applied_steps'] += 1
        assert not verify_events(config, events, sum(ticks), 'submitted')
    finally:
        session.close()


@pytest.mark.parametrize('duration', [8_000_000, 8_000_001, 99_000_000])
def test_deadline_precedes_action(tmp_path, duration):
    backend = ClockFixture('tower')
    session = Session(backend, tmp_path, 'synthetic_fixture', lambda p: None)
    session.api_clock = ApiClock('running', 2)
    try:
        session.start()
        packet = session.request(envelope(1, 0, duration, {'op': 'wait'}))
        assert backend.executions == 0 and backend.episode.physics_steps == 2
        assert session.completed and packet['state']['status'] == 'budget_exhausted'
    finally:
        session.close()


def test_action_cutoff_and_no_duplicate_dispatch(tmp_path):
    backend = ClockFixture('tower')
    session = Session(backend, tmp_path, 'synthetic_fixture', lambda p: None)
    session.api_clock = ApiClock('paused', 1)
    try:
        session.start()
        first = envelope(1, 0, 100, {'op': 'observe'})
        session.request(first)
        with pytest.raises(ValueError):
            session.api_clock.dispatch(session, first)
        assert backend.episode.used == 1
        def execute(request):
            backend.episode.physics_steps += 1
            backend._after_step()
            raise DecisionDeadline
        backend.execute = execute
        backend.hold_measured = lambda: None
        session.request(envelope(2, 100, 300, {'op': 'wait'}))
        assert session.completed and backend.episode.physics_steps == 1
        assert '"partial_action": true' in (tmp_path / 'events.jsonl').read_text()
    finally:
        session.close()


def test_balanced_pairs_and_fault_denominator():
    config = {'models': [dict(label='a', model='A', provider='p', tier='t', base_url='https://example.org/v1')],
              'openings': [dict(task='goalkeeper', seed=s, deadline_steps=20) for s in range(3)]}
    plan = pairs.schedule(config)
    assert [r['mode'] for r in plan[:4]] == ['paused','running','running','paused']
    results = [{**r, 'initial_hash':'h', 'rtt_ns':[100], 'card':{'complete':r['mode']=='paused'}} for r in plan]
    results[2] = {**plan[2], 'failure':'timeout'}
    results[-1]['initial_hash'] = 'different'
    row, = pairs.summarize(plan, results)
    assert (row['completed_pairs'], row['planned_pairs'], row['failed_runs'], row['mismatched_openings']) == (1,3,1,1)
    assert row['paused']['success_rate'] == 1 and row['running']['success_rate'] == 0


@pytest.mark.parametrize('done', [True, False])
def test_stream_measures_until_done_and_collects_fragmented_arguments(done):
    from agentbenchmark.api_policy import receive_completion, robot_command

    def event(function):
        delta = {'tool_calls': [{'index': 0, 'function': function}]}
        return ('data: ' + json.dumps({'choices': [{'index': 0, 'delta': delta}]}) + '\n\n').encode()

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield event({'name': 'robot', 'arguments': '{"request":'})
            yield event({'arguments': '{"op":"observe"}}'})
            if done:
                yield b'data: [DONE]\n'
                yield b'\n'
                raise AssertionError('Do not wait on HTTP EOF after the complete stream')

    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Stream()))) as client:
        request = client.build_request('POST', 'http://127.0.0.1/test')
        if done:
            _, reply = receive_completion(client, request, True)
            assert robot_command(reply) == {'op': 'observe'}
        else:
            with pytest.raises(ValueError, match='before'):
                receive_completion(client, request, True)


def test_rate_limit_is_logged_once_and_never_dispatched(tmp_path):
    backend = ClockFixture('tower', 100)
    session = Session(backend, tmp_path, 'synthetic_fixture', lambda p: None)
    packet = session.start()
    png = tmp_path / 'rgb.png'
    png.write_bytes(b'fixture')
    packet['images'] = dict.fromkeys(packet['images'], str(png))
    log = io.StringIO()
    try:
        with httpx.Client(base_url='http://127.0.0.1/v1',
                          transport=httpx.MockTransport(lambda _: httpx.Response(429))) as client:
            with pytest.raises(httpx.HTTPStatusError):
                play(client, SimpleNamespace(receive=lambda: packet), 'tower', 'a', {}, tmp_path, 10, log)
        assert json.loads(log.getvalue())['http_status'] == 429 and backend.episode.used == 0
    finally:
        session.close()


def test_thinking_mode_keeps_the_tool_call_and_receipt_in_history(tmp_path):
    backend = ClockFixture('tower', 100)
    session = Session(backend, tmp_path, 'synthetic_fixture', lambda p: None)
    session.api_clock = ApiClock('paused', None)
    png = tmp_path / 'rgb.png'
    png.write_bytes(b'fixture')
    prompts = []

    def provider(request):
        body = json.loads(request.content)
        assert body['tool_choice'] == 'auto'
        prompts.append(body['messages'])
        seq = len(prompts)
        action = dict(op='observe') if seq == 1 else dict(op='submit', reason='done')
        call = dict(id=f'call-{seq}', type='function',
                    function=dict(name='robot', arguments=json.dumps({'request': action})))
        message = dict(content='', reasoning_content=f'decision-{seq}', tool_calls=[call])
        return httpx.Response(200, json={'model': 'test-flash', 'choices': [{'message': message}]})

    def paths(packet):
        if 'images' in packet:
            packet['images'] = dict.fromkeys(packet['images'], str(png))
        return packet

    robot = SimpleNamespace(receive=lambda: paths(session.start()),
                            send=lambda value: paths(session.request(json.dumps(value))))
    try:
        with httpx.Client(base_url='https://example.org/v1', transport=httpx.MockTransport(provider)) as client:
            result = play(client, robot, 'tower', 'test-flash', {}, tmp_path, None, io.StringIO(),
                          preserve_tool_history=True)
        assistant, feedback = [message for message in prompts[1] if message['role'] in ('assistant', 'tool')]
        assert assistant['reasoning_content'] == 'decision-1'
        assert assistant['tool_calls'][0]['id'] == feedback['tool_call_id'] == 'call-1'
        assert result['response_models'] == ['test-flash'] and backend.episode.used == 2
    finally:
        session.close()


@pytest.mark.parametrize('explicit_archive', [False, True])
def test_batch_cli_runs_two_fresh_closed_loops(tmp_path, monkeypatch, explicit_archive):
    """Real batch, API policy and native session; replace only GPU and HTTP provider."""
    from agentbenchmark.dynamic_session import DynamicSession
    from test_dynamic_session import DynamicFixture

    sessions = []
    class LocalRobot:
        def __init__(self, command, stderr, timeout, secret_env):
            self.directory = Path(command[command.index('--output') + 1])
            self.directory.mkdir()
            backend = DynamicFixture('goalkeeper', 100)
            backend.dt = .004
            backend.sim_step = lambda render: None
            backend._after_step = lambda: backend.physics_observer()
            self.session = DynamicSession(backend, self.directory, 'synthetic_fixture', lambda p: None)
            self.session.api_clock = ApiClock(command[command.index('--api-clock') + 1], 20000)
            self.png = self.directory / 'rgb.png'
            self.png.write_bytes(b'cpu fixture')
            self.process = SimpleNamespace(stdin=io.BytesIO(), wait=lambda timeout: 0)
            sessions.append(self)
            (self.directory / 'initialization.json').write_text('{"initial": {"tick": 0}}')

        def public(self, packet):
            packet['images'] = dict.fromkeys(packet['images'], str(self.png))
            return packet

        def receive(self):
            return self.public(self.session.start())

        def send(self, request):
            return self.public(self.session.request(json.dumps(request)))

        def close(self):
            self.session.close()

    observed = []
    def provider(request):
        messages = json.loads(request.content)['messages']
        public = json.loads(messages[-2]['content'])
        state = public['state']
        observed.append((state['interactions'], state['physics_steps']))
        cmd = {'op':'start'} if state['interactions'] == 0 else {'op':'submit', 'reason':'complete'}
        function = {'name':'robot', 'arguments':json.dumps({'request':cmd})}
        return httpx.Response(200, json={'choices':[{'message':{'tool_calls':[{'function':function}]}}]})

    original = httpx.Client
    monkeypatch.setattr(pairs.httpx, 'Client', lambda **kw: original(transport=httpx.MockTransport(provider), **kw))
    monkeypatch.setattr(pairs, 'RobotProcess', LocalRobot)
    monkeypatch.setattr(pairs, 'score_run', lambda root: {'complete':False, 'scene_sha256':'fixture'})
    config = {'models':[dict(label='A', model='A', provider='fixture',tier='default',base_url='http://127.0.0.1/v1')],
              'openings':[dict(task='goalkeeper', seed=1, deadline_steps=20000)]}
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    out = tmp_path / 'batch'
    archive = tmp_path / ('verified' if explicit_archive else 'batch.archive')
    argv = ['run_api_pairs', '--config', str(path), '--execute', '--output', str(out)]
    if explicit_archive:
        argv.extend(['--archive-root', str(archive)])
    monkeypatch.setattr('sys.argv', argv)
    assert pairs.main() == 0
    assert observed[:3] == [(0,0),(1,0),(0,0)] and observed[3][1] >= 1
    assert len(sessions) == 2 and all(robot.session.completed for robot in sessions)
    from scripts.lossless_run_archive import restore_run
    for index in range(2):
        name = f'run_{index:04d}'
        dest = tmp_path / f'restored-{index}'
        restore_run(archive / name, dest)
        raw = dest / 'policy/native_trace/trace-api'
        assert json.loads((raw / 'payloads/00001-request.json').read_bytes())['model'] == 'A'
        assert json.loads((raw / 'responses/00001-response.bin').read_bytes())['choices']
        assert (dest / 'api.jsonl').read_bytes() == (out / name / 'api.jsonl').read_bytes()
    assert (archive / 'summary.json').read_bytes() == (out / 'summary.json').read_bytes()
    row, = json.loads((out / 'summary.json').read_text())
    assert row['completed_pairs'] == 1
    assert row['paused']['mean_calls'] == row['running']['mean_calls'] == 2


def test_overlapping_wait_produces_same_trajectory_and_receipts(tmp_path):
    # Includes cumulative rounding, a recall, and a command which arrives past the cutoff.
    outcomes = []
    for overlap in (False, True):
        root = tmp_path / str(overlap)
        root.mkdir()
        backend = ClockFixture('tower')
        session = Session(backend, root, 'synthetic_fixture', lambda p: None)
        clock = session.api_clock = ApiClock('running', 6)
        session.start()
        try:
            for seq, start, end, command in (
                (1, 0, 5_000_000, {'op': 'observe', 'history_step': 0, 'camera': 'cam_head'}),
                (2, 8_000_000, 8_750_000, None),
                (3, 9_000_000, 109_000_000, {'op': 'wait', 'physics_steps': 10}),
            ):
                if overlap:
                    used = session.episode.used
                    for through in (start, (start + end) // 2, end):
                        clock.advance_pending(session, seq, start, through)
                    assert session.episode.used == used
                session.request(envelope(seq, start, end, command))
            assert session.completed
        finally:
            session.close()
        events = [e for line in (root/'events.jsonl').read_text().splitlines()
                  if (e := json.loads(line))['event'] == 'api_clock']
        assert sum(e['preapplied_steps'] for e in events) == (6 if overlap else 0)
        assert verify_events({'mode':'running', 'deadline_steps':6}, events, 6, 'budget_exhausted')
        for e in events:
            del e['preapplied_steps'], e['overlapped_steps'], e['wall_time']
        outcomes.append((events, (root/'trace.json').read_bytes(), (root/'score.json').read_bytes()))
    assert outcomes[0] == outcomes[1]


def test_pending_clock_requires_matching_receipt(tmp_path):
    backend = ClockFixture('tower')
    session = Session(backend, tmp_path, 'synthetic_fixture', lambda p: None)
    clock = session.api_clock = ApiClock('running', 8)
    try:
        session.start()
        clock.advance_pending(session, 1, 50, 4_000_050)
        with pytest.raises(ValueError):
            clock.dispatch(session, envelope(1, 50, 3_000_050, None))
        with pytest.raises(ValueError):
            clock.advance_pending(session, 2, 50, 4_000_050)
        with pytest.raises(ValueError):
            ApiClock('paused', 8).advance_pending(session, 1, 50, 4_000_050)
    finally:
        session.close()


def test_waiting_for_provider_really_overlaps_physics(tmp_path):
    from threading import Event
    import time
    from agentbenchmark.api_policy import overlapped_completion

    advanced = Event()
    backend = ClockFixture('tower')
    session = Session(backend, tmp_path, 'synthetic_fixture', lambda p: None)
    clock = session.api_clock = ApiClock('running', 25)

    class NativeInput:
        def write(self, data):
            op, seq, sent, through = data.decode().split()
            assert op == 'clock-progress'
            clock.advance_pending(session, int(seq), int(sent), int(through))
            advanced.set()

        def flush(self):
            pass

    def provider(request):
        assert advanced.wait(5)
        assert session.episode.physics_steps == 25 and session.episode.used == 0
        return httpx.Response(200, json={'choices': []})

    try:
        session.start()
        with httpx.Client(transport=httpx.MockTransport(provider)) as client:
            req = client.build_request('POST', 'http://127.0.0.1/mock')
            sent, received, _ = overlapped_completion(
                client, req, [], SimpleNamespace(process=SimpleNamespace(stdin=NativeInput())), 1, 25)
        session.request(envelope(1, sent, received, None))
        event = next(e for line in (tmp_path/'events.jsonl').read_text().splitlines()
                     if (e := json.loads(line))['event'] == 'api_clock')
        assert event['overlapped_steps'] == event['applied_steps'] == 25
    finally:
        session.close()
