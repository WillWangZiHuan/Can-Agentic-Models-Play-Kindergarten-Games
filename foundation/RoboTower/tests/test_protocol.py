import pytest
import unittest
from robotower.protocol import Episode


class BudgetTest(unittest.TestCase):
    def test_failed_or_observation_requests_consume_budget(self):
        e=Episode(2)
        e.begin(); e.finish()
        e.begin(); e.finish()
        self.assertEqual(e.status,'budget_exhausted')
        with self.assertRaises(RuntimeError):e.begin()

    def test_voluntary_submit_on_last_request(self):
        e=Episode(1)
        e.begin(); e.finish(submitted=True)
        self.assertEqual(e.status,'submitted')

    def test_default_is_100_and_interrupt_is_not_submission(self):
        e=Episode()
        self.assertEqual(e.budget, 100)
        for _ in range(99):e.begin();e.finish()
        self.assertEqual(e.status,'running')
        e.interrupt()
        self.assertEqual(e.status,'interrupted')

if __name__=='__main__':unittest.main()


def test_wire_budget_failures_depth_rejection_and_terminal_guard():
    import json, pytest
    from robotower.protocol import process_request
    e=Episode(); executed=[]
    def execute(request):
        executed.append(request)
        return {'executed': False, 'planning_status': 'failed'}
    lines=['not json', '[]', '{"op":"depth_points"}', '{"op":"move","arm":"left_arm","tcp":[0,0,1]}']
    for line in lines: process_request(line,e,execute)
    for _ in range(96): process_request('{"op":"observe"}',e,execute)
    assert e.used == 100 and e.status == 'budget_exhausted' and len(executed)==1
    with pytest.raises(RuntimeError):process_request('{"op":"move","arm":"left_arm","tcp":[0,0,1]}',e,execute)
    assert len(executed)==1
    for budget in (None, 0, 101, True):
        with pytest.raises(ValueError):Episode(budget)


def test_last_request_can_submit_and_infrastructure_error_propagates():
    import pytest
    from robotower.protocol import process_request
    e=Episode(1)
    process_request('{"op":"submit","reason":"done"}',e,lambda r: None)
    assert e.status == 'submitted'
    def broken(_): raise RuntimeError('transport lost')
    e=Episode()
    with pytest.raises(RuntimeError):process_request('{"op":"move","arm":"left_arm","tcp":[0,0,1]}',e,broken)
    e.interrupt()
    assert e.used==1 and e.status=='interrupted'


@pytest.mark.parametrize('error', [ValueError, KeyError, TypeError, RuntimeError])
def test_native_exceptions_interrupt_without_replay(error):
    from robotower.protocol import process_request
    e = Episode(); calls = []
    def execute(request):
        calls.append(request)
        raise error('native fault after possible motion')
    with pytest.raises(error):
        process_request('{"op":"wait"}', e, execute)
    assert len(calls) == 1 and e.used == 1 and e.status == 'interrupted'
    with pytest.raises(RuntimeError):
        process_request('{"op":"wait"}', e, execute)
    assert len(calls) == 1


@pytest.mark.parametrize('command', [
    {'op': 'wait', 'physics_steps': True}, {'op': 'wait', 'physics_steps': 251},
    {'op': 'move'}, {'op': 'move', 'arm': [], 'tcp': [0,0,1]},
    {'op': 'move', 'arm': 'left_arm', 'tcp': [True,0,1]},
    {'op': 'move', 'arm': 'left_arm', 'tcp': [0,0,1], 'orientation_wxyz': [0,0,0,0]},
    {'op': 'gripper', 'arm': 'left_arm', 'opening': float('nan')},
    {'op': 'observe', 'history_step': 0, 'camera': 'cam_head'},
    {'op': 'submit', 'reason': '  '}, {'op': 'act', 'control': {}},
])
def test_invalid_requests_spend_exactly_one_without_native_execution(command):
    import json
    from robotower.protocol import process_request
    e = Episode(1)
    def forbidden(_): raise AssertionError('invalid request reached native execution')
    reply = process_request(json.dumps(command), e, forbidden)
    assert reply == {'executed': False, 'error': 'invalid_request'}
    assert e.used == 1 and e.status == 'budget_exhausted'
