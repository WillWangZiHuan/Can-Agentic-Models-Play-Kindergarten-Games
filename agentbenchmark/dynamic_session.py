"""Dynamic lifecycle reuses recording/observations; adds explicit apparatus start."""
import json
from .session import Session
from .dynamic_protocol import process_request
from .evaluation import evaluate


class DynamicSession(Session):
    def process(self, line, execute):
        return process_request(line, self.episode, execute, task=self.backend.task_scene.task)

    def _finalize(self):
        self.recorder.decision_end()
        self.backend.advance_evaluation(round(3/self.backend.dt))
        trace=self.recorder.finish()
        contacts=self.backend.audit_contacts(trace)
        result=evaluate(self.backend.task_scene,trace,contacts)
        result.update(termination=self.episode.status,contact_audit=contacts)
        with (self.directory/'score.json').open('x') as stream:
            json.dump(result,stream,ensure_ascii=False,allow_nan=False,indent=2)
        self.completed=True
