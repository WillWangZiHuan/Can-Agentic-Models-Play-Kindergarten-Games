"""Run independent policy conversations against sessions owned by one simulation thread."""
from concurrent.futures import Future, ThreadPoolExecutor
import json
from queue import SimpleQueue
from threading import Lock


class SessionTransport:
    """The same receive/send interface used by the normal synchronous API policy."""

    def __init__(self, session, submit):
        self.session = session
        self.submit = submit

    def receive(self):
        return self.submit(self.session.start)

    def send(self, envelope):
        line = json.dumps(envelope, ensure_ascii=False, allow_nan=False)
        return self.submit(self.session.request, line)

    def advance_clock(self, seq, sent, through):
        return self.submit(self.session.api_clock.advance_pending, self.session, seq, sent, through)


def run_sessions(sessions, policy):
    """Run policy(key, transport) per session and return a result or error per key.

    The caller owns session construction and cleanup. Each session must already
    have its own physical scene, output directory and clock. Dispatch touches
    Kit only on the calling thread and leaves its Python event loop under Kit's control.
    """
    if not sessions:
        return {}
    inbox = SimpleQueue()
    pending = set()
    lock = Lock()
    stopped = False

    def submit(function, *args):
        reply = Future()
        with lock:
            if stopped:
                raise RuntimeError('Simulation dispatch stopped')
            pending.add(reply)
            inbox.put((function, args, reply))
        try:
            return reply.result()
        finally:
            with lock:
                pending.discard(reply)

    with ThreadPoolExecutor(max_workers=len(sessions), thread_name_prefix='policy') as workers:
        jobs = {}
        try:
            for key, session in sessions.items():
                job = workers.submit(policy, key, SessionTransport(session, submit))
                jobs[job] = key
                job.add_done_callback(inbox.put)
            results = {}
            while jobs:
                message = inbox.get()
                if isinstance(message, Future):
                    key = jobs.pop(message)
                    results[key] = message.exception() or message.result()
                    continue
                function, args, reply = message
                try:
                    reply.set_result(function(*args))
                except Exception as error:
                    reply.set_exception(error)
            return results
        finally:
            with lock:
                stopped = True
                # A shutdown during an action must release every waiting policy.
                for reply in pending:
                    if not reply.done():
                        reply.set_exception(RuntimeError('Simulation dispatch interrupted'))
