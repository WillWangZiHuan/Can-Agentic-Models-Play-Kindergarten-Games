"""Exactly-once writes to a fresh local JSONL subprocess; never retry or kill it."""
import json
import os
import queue
import subprocess
import threading


class RobotProcess:
    def __init__(self, command, stderr_path, timeout=900, secret_env=None):
        self.timeout = timeout
        self.log = stderr_path.open('wb')
        environment = dict(os.environ)
        if secret_env: environment.pop(secret_env, None)
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, start_new_session=True, env=environment)
        except Exception:
            self.log.close()
            raise
        self.queue = queue.Queue()
        def read():
            try:
                while True:
                    line = self.process.stdout.readline(8 * 1024 * 1024 + 1)
                    self.queue.put(line)
                    if not line or len(line) > 8 * 1024 * 1024:
                        break
            except Exception:
                self.queue.put(b'')
        threading.Thread(target=read, daemon=True).start()

    def receive(self):
        try:
            line = self.queue.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError('Robot reply is unresolved; do not replay') from None
        if not line or len(line) > 8 * 1024 * 1024 or not line.endswith(b'\n'):
            raise RuntimeError('Missing or invalid robot reply; inspect retained stderr')
        return json.loads(line)

    def send(self, request):
        data = json.dumps(request, ensure_ascii=False, allow_nan=False).encode() + b'\n'
        self.process.stdin.write(data)
        self.process.stdin.flush()
        return self.receive()

    def close(self):
        # EOF asks the existing runner to finish its current work and retain
        # evidence. No signals, reset, replay, GPU cancellation or restart.
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self.log.close()
        if self.process.poll() is not None:
            self.process.stdout.close()
        return {'pid':self.process.pid, 'returncode':self.process.poll(),
                'still_running':self.process.poll() is None}
