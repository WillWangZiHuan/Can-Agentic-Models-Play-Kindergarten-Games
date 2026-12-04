"""One sequential episode: no retries, no reset, no truth-derived policy feedback."""
from dataclasses import asdict
import json
from pathlib import Path
import time

from .evaluation import evaluate
from .observation import validate
from .protocol import process_request
from .trajectory import TrajectoryRecorder


class Session:
    """Native and CPU test backends share exactly this request/finalization path."""
    def __init__(self, backend, directory, source, send_reply):
        self.backend, self.directory = backend, Path(directory)
        self.episode = backend.episode
        self.send_reply = send_reply
        self.journal = (self.directory / "events.jsonl").open("x")
        self.recorder = TrajectoryRecorder(self.directory, backend.task_scene, backend.dt, source)
        self.pending = self.directory / "pending_request.json"
        self.completed = False
        self.started = False

    def record(self, value):
        self.journal.write(json.dumps({"wall_time": time.time(), **value}, allow_nan=False) + "\n")
        self.journal.flush()

    def _capture(self):
        tick = self.recorder.count
        self.recorder.append(tick, self.backend.capture_frame(tick))
        self.backend.record_contacts(tick)

    def _observe(self, event, feedback=None):
        value = self.backend.observe(event, feedback)
        validate(value, self.backend.task_scene.task, self.episode.budget)
        self.record({"event": "wire_reply", "payload": value})
        return value

    def start(self):
        if self.started:
            raise RuntimeError("Session already started")
        self.started = True
        self._capture()
        self.backend.physics_observer = self._capture
        reply = self._observe("ready")
        self.send_reply(reply)
        return reply

    def process(self, line, execute):
        return process_request(line, self.episode, execute)

    def request(self, line):
        if not self.started or self.episode.status != "running" or self.pending.exists():
            raise RuntimeError("No active decision or an unconfirmed request exists")
        pending = {"interaction": self.episode.used + 1, "request_line": line, "sent_at": time.time()}
        with self.pending.open("x") as target:
            json.dump(pending, target)
        self.record({"event": "request", **pending})
        try:
            if getattr(self, 'api_clock', None) is None:
                feedback, recall = self.process(line, self.backend.execute), False
            else:
                feedback, recall = self.api_clock.dispatch(self, line)
            if self.episode.status in ("submitted", "budget_exhausted"):
                self._finalize()
            reply = {"event": "history_lookup"} if recall else self._observe("result", feedback)
            self.send_reply(reply)
        except BaseException:
            self.episode.interrupt()
            self.record({"event": "interrupted", "interaction": self.episode.used,
                         "unconfirmed_request_retained": True})
            raise
        self.pending.unlink()
        return reply

    def _finalize(self):
        self.recorder.decision_end()
        self.backend.advance_evaluation(round(3 / self.backend.dt))
        if self.backend.task_scene.task == "domino":
            self.recorder.trigger()
            # Fixed evaluator actuator; no teleport, policy command or state-dependent retry.
            self.backend.trigger_domino()
            self.backend.advance_evaluation(round(3 / self.backend.dt))
        trace = self.recorder.finish()
        contact_audit = self.backend.audit_contacts(trace)
        result = evaluate(self.backend.task_scene, trace, contact_audit)
        result.update(termination=self.episode.status, contact_audit=contact_audit)
        with (self.directory / "score.json").open("x") as target:
            json.dump(result, target, ensure_ascii=False, allow_nan=False, indent=2)
        self.completed = True

    def close(self):
        self.backend.physics_observer = None
        self.episode.interrupt()
        self.recorder.close()
        self.journal.close()
        with (self.directory / "episode.json").open("x") as target:
            json.dump({**asdict(self.episode), "recording_completed": self.completed,
                       "unconfirmed_request": self.pending.exists(),
                       "native_task_accepted": False}, target, indent=2)
