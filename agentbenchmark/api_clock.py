"""Trusted client receipts for the v9 synchronous robot interface."""
from bisect import bisect_right
import json
import time

STEP_NS = 4_000_000
MODES = ('paused', 'running')


class DecisionDeadline(Exception):
    """The active command requested another step at the decision deadline."""


class ApiClock:
    def __init__(self, mode, deadline_steps):
        no_deadline = mode == 'paused' and deadline_steps is None
        if (mode not in MODES or
                not (no_deadline or type(deadline_steps) is int and deadline_steps > 0)):
            raise ValueError('Invalid clock mode or decision deadline')
        self.mode = mode
        self.deadline = deadline_steps
        self.total_ns = 0
        self.calls = 0
        self.last_received = 0
        self.pending_clock = None
        self.step_times = []

    def delay_steps(self, elapsed_ns):
        def ticks(ns):
            return (ns + STEP_NS - 1) // STEP_NS
        return ticks(self.total_ns + elapsed_ns) - ticks(self.total_ns)

    @staticmethod
    def advance(session, steps, step_times=None):
        for _ in range(steps):
            session.backend.sim_step(render=False)
            session.episode.physics_steps += 1
            session.backend._after_step()
            if step_times is not None:
                step_times.append(time.monotonic_ns())

    def advance_pending(self, session, call_id, sent_ns, through_ns):
        """Apply only time already spent waiting for this call's complete response."""
        if (self.mode != 'running' or any(type(v) is not int for v in (call_id, sent_ns, through_ns))
                or call_id != self.calls + 1 or not self.last_received <= sent_ns <= through_ns):
            raise ValueError('Invalid pending clock update')
        begin = session.episode.physics_steps
        if self.pending_clock is not None:
            prior_sent, prior_through, begin = self.pending_clock
            if sent_ns != prior_sent or through_ns < prior_through:
                raise ValueError('Pending clock update changed call or moved backwards')
        self.pending_clock = (sent_ns, through_ns, begin)
        target = min(self.deadline, begin + self.delay_steps(through_ns - sent_ns))
        self.advance(session, target - session.episode.physics_steps, self.step_times)

    def dispatch(self, session, line):
        envelope = json.loads(line)
        if set(envelope) != {'receipt', 'command'}:
            raise ValueError('Expected a client timing receipt and one command')
        receipt = envelope['receipt']
        if set(receipt) != {'call_id', 'sent_ns', 'received_ns'}:
            raise ValueError('Incomplete client timing receipt')
        seq, sent, received = (receipt[k] for k in ('call_id', 'sent_ns', 'received_ns'))
        if (any(type(n) is not int for n in (seq, sent, received)) or seq != self.calls + 1
                or not self.last_received <= sent <= received):
            raise ValueError('Unexpected call number or non-monotonic timestamps')
        backend, episode = session.backend, session.episode
        begin = episode.physics_steps
        if self.pending_clock is not None:
            prior_sent, through, begin = self.pending_clock
            if sent != prior_sent or received < through:
                raise ValueError('Completed receipt contradicts the pending clock')
        elapsed = received - sent
        delay = self.delay_steps(elapsed) if self.mode == 'running' else 0
        if self.deadline is not None:
            delay = min(delay, self.deadline - begin)
        advanced = episode.physics_steps - begin
        if not 0 <= advanced <= delay:
            raise ValueError('Pending simulation exceeds the completed receipt')
        overlapped = bisect_right(self.step_times, received)
        self.step_times.clear()
        self.advance(session, delay - advanced)
        self.total_ns += elapsed
        self.calls = seq
        self.last_received = received
        self.pending_clock = None
        arrival = episode.physics_steps
        command = envelope['command']
        recall = isinstance(command, dict) and command.get('op') == 'observe' and 'history_step' in command
        truncated = False

        def execute(action):
            nonlocal truncated
            try:
                return backend.execute(action)
            except DecisionDeadline:
                truncated = True
                backend.hold_measured()
                return {'executed': episode.physics_steps > arrival}

        if arrival == self.deadline:
            episode.begin()
            episode.finish()
            feedback = {'executed': False}
        elif recall:
            feedback = None
        else:
            feedback = session.process(json.dumps(command), execute)
        if episode.physics_steps == self.deadline:
            episode.status = 'budget_exhausted'
        session.record({'event': 'api_clock', 'mode': self.mode, **receipt, 'rtt_ns': elapsed,
                        'begin_tick': begin, 'applied_steps': arrival - begin, 'preapplied_steps': advanced,
                        'overlapped_steps': overlapped,
                        'end_tick': episode.physics_steps, 'deadline_steps': self.deadline,
                        'command': command, 'feedback': feedback, 'partial_action': truncated,
                        'termination': 'time_limit' if episode.physics_steps == self.deadline else episode.status})
        return feedback, recall and episode.status == 'running'


def verify_events(config, events, decision_tick, status):
    """Recompute every charged delay from receipt timestamps and the physics trace boundary."""
    total = previous = tick = last_received = 0
    deadline = config['deadline_steps']
    if not events:
        return False
    for seq, event in enumerate(events, 1):
        sent, received = event['sent_ns'], event['received_ns']
        if not last_received <= sent <= received or event['call_id'] != seq:
            return False
        elapsed = received - sent
        total += elapsed
        rounded = (total + STEP_NS - 1) // STEP_NS
        applied = min(rounded - previous, deadline - tick) if config['mode'] == 'running' else 0
        end = event['end_tick']
        if (event['mode'] != config['mode'] or event['deadline_steps'] != deadline
                or event['begin_tick'] != tick or event['rtt_ns'] != elapsed
                or event['applied_steps'] != applied or end < tick + applied
                or (deadline is not None and end > deadline)
                or (seq < len(events) and (end == deadline or event['termination'] != 'running'))):
            return False
        previous, tick, last_received = rounded, end, received
    return tick == decision_tick and events[-1]['termination'] == ('time_limit' if tick == deadline else status)
