"""Exercise the real policy, clock and score lifecycle across independent synthetic scenes."""
import io
import json
from threading import Barrier, Event, get_ident

import httpx

from agentbenchmark.api_clock import ApiClock, verify_events
from agentbenchmark.api_policy import play
from agentbenchmark.interleaved_sessions import run_sessions
from agentbenchmark.session import Session
from test_api_clock import ClockFixture


def test_twenty_policies_wait_together_and_ready_actions_overtake(tmp_path):
    count = 20
    all_waiting = Barrier(count)
    second_lane_acted = Event()
    simulation_thread = get_ident()
    sessions = {}
    order = []

    class Backend(ClockFixture):
        def observe(self, event, feedback=None):
            assert get_ident() == simulation_thread
            packet = super().observe(event, feedback)
            packet['images'] = dict.fromkeys(packet['images'], str(self.png))
            return packet

        def execute(self, request):
            assert get_ident() == simulation_thread
            order.append(self.key)
            if self.key == 1:
                assert sessions[0].episode.physics_steps == 0
                second_lane_acted.set()
            return super().execute(request)

    for key in range(count):
        root = tmp_path / str(key)
        root.mkdir()
        backend = Backend('tower', 3)
        backend.key = key
        backend.png = root / 'rgb.png'
        backend.png.write_bytes(f'test-pixels-{key}'.encode())
        session = Session(backend, root, 'synthetic_fixture', lambda reply: None)
        session.api_clock = ApiClock('paused', None)
        sessions[key] = session

    def policy(key, robot):
        calls = 0

        def provider(request):
            nonlocal calls
            calls += 1
            if calls == 1:
                all_waiting.wait(timeout=20)
                if key == 0:
                    assert second_lane_acted.wait(timeout=10)
                command = {'op': 'wait', 'physics_steps': 1}
            else:
                command = {'op': 'submit', 'reason': str(key)}
            tool = {'function': {'name': 'robot', 'arguments': json.dumps({'request': command})}}
            return httpx.Response(200, json={'choices': [{'message': {'tool_calls': [tool]}}]})

        with httpx.Client(base_url='http://fixture/', transport=httpx.MockTransport(provider)) as client:
            return play(client, robot, 'tower', 'fixture', {}, tmp_path / str(key), None, io.StringIO(),
                        budget=3)

    try:
        results = run_sessions(sessions, policy)
        assert order.index(1) < order.index(0)
        reference = tmp_path / 'serial'
        reference.mkdir()
        serial = Session(ClockFixture('tower', 3), reference, 'synthetic_fixture', lambda reply: None)
        try:
            serial.start()
            serial.request(json.dumps({'op': 'wait', 'physics_steps': 1}))
            serial.request(json.dumps({'op': 'submit', 'reason': 'serial'}))
        finally:
            serial.close()
        expected_score = json.loads((reference / 'score.json').read_text())
        for key, result in results.items():
            if isinstance(result, BaseException):
                raise result
            assert result['last_command'] == {'op': 'submit', 'reason': str(key)}
            root = tmp_path / str(key)
            assert json.loads((root / 'score.json').read_text()) == expected_score
            events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
            clocks = [e for e in events if e['event'] == 'api_clock']
            assert verify_events(dict(mode='paused', deadline_steps=None), clocks, 1, 'submitted')
    finally:
        for session in sessions.values():
            session.close()


def test_provider_failure_is_local_and_another_scene_can_finish():
    class Scene:
        def __init__(self):
            self.commands = []

        def start(self):
            return 'ready'

        def request(self, line):
            self.commands.append(json.loads(line))
            return 'recorded'

    scenes = {key: Scene() for key in ('delayed', 'healthy')}

    def policy(key, robot):
        assert robot.receive() == 'ready'
        if key == 'delayed':
            raise TimeoutError('provider timeout')
        return robot.send({'op': 'submit'})

    results = run_sessions(scenes, policy)
    assert isinstance(results['delayed'], TimeoutError)
    assert results['healthy'] == 'recorded'
    assert scenes['delayed'].commands == []
    assert scenes['healthy'].commands == [{'op': 'submit'}]
