"""Frozen pilot protocol, independent of simulator and model."""
from dataclasses import dataclass
import json
from robotower.commands import validate_request

VERSION = 'robotower-pilot-v1'
DEFAULT_BUDGET = 100
LAYOUT_IDS = (0, 1, 2)
PROMPT_VERSION = 'robotower-prompt-v2'
INSTRUCTION = 'Use the tabletop materials to build the tallest freestanding stable structure you can. Release the materials, withdraw both arms and submit.'

# Public task rules, separate from the task sentence and tool mechanics.
EVALUATION_RULES = {
    'interactions': 'The episode permits up to 100 interactions. Each move, gripper, wait, observe, act or submit costs one, including failed and invalid requests. Initial and action-attached observations and historical image lookups are free. Include release, withdrawal and submission in the budget.',
    'termination': 'Submit early or on the 100th request to record a submission. Any other final request exhausts the budget. The controller holds its final targets for another 3 seconds of evaluation.',
    'submission': 'The primary score is stable height at submission. A qualifying structure connects to the table and remains at least 10 mm from the robot throughout the 3 seconds. During the last 1 second, for each material corner the norm of the vector of per-axis position ranges must be at most 2 mm. For each qualifying structure take its minimum top height over that last second. The highest qualifying value wins, or zero if none qualify. Include all materials, even those left at their starting positions.',
    'process_peak': 'Record the highest point of all materials at every physics step from the initial valid observation through the last interaction, including held, airborne and moving pieces. Use this peak as a process measure and rank by submitted stable height.',
    'height_reference': 'Both heights are measured relative to the tabletop surface.',
    'physics': 'Actions and waits advance physics by their specified number of 0.004 s steps. Physics pauses between requests.',
}



@dataclass
class Episode:
    # Development choice: each request including observation/failure costs one
    # interaction; primitive physics duration is bounded separately by runner.
    budget: int = DEFAULT_BUDGET
    used: int = 0
    physics_steps: int = 0
    status: str = 'running'

    def __post_init__(self):
        if type(self.budget) is not int or not 1 <= self.budget <= DEFAULT_BUDGET:
            raise ValueError('budget must be 1..100; only 100 is a standard pilot episode')

    def begin(self):
        if self.status != 'running' or self.used >= self.budget:
            raise RuntimeError('episode is already terminal or budget exhausted')
        self.used += 1

    def finish(self, submitted=False):
        if self.status != 'running':
            raise RuntimeError('episode is already terminal')
        if submitted:
            self.status = 'submitted'
        elif self.budget is not None and self.used >= self.budget:
            self.status = 'budget_exhausted'

    def interrupt(self):
        if self.status == 'running':
            self.status = 'interrupted'


def process_request(line, episode, execute):
    """One wire command = one interaction, including parse/planning failures.

    Native/infrastructure exceptions propagate, rather than becoming an agent
    failure or triggering a retry. No command is ever replayed here.
    """
    episode.begin()
    submitted = False
    try:
        request = json.loads(line)
        validate_request(request)
    except (ValueError, KeyError, TypeError, OverflowError):
        episode.finish()
        return {'executed': False, 'error': 'invalid_request'}
    # Execution exceptions are infrastructure failures, even when their Python
    # type is ValueError/KeyError/TypeError. Never hide a partly executed action.
    try:
        op = request['op']
        if op in ('move', 'gripper', 'wait', 'act'):
            response = execute(request)
        elif op == 'observe':
            response = {}
        elif op == 'submit':
            submitted = True
            response = {'executed': True}
        else:
            raise ValueError('Unknown operation')
    except Exception:
        episode.interrupt()
        raise
    episode.finish(submitted)
    return response
