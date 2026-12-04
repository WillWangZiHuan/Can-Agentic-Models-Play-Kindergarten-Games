"""Loopback-only request projection for the native client's HTTP transport.

AgentBenchmark streaming lifecycle adapter; based on the pinned RoboTower transport.
Preserves native thread state. Never persists authentication headers.
Only the fixed upstream Responses endpoint is reachable through this adapter.
"""
import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import ssl
import threading
import time
from urllib.parse import urlsplit
import uuid

import httpx

from robotower.visual_history import sha


VERSION = 'tabletop-response-stream-v5'


@contextmanager
def inference_stream(client, url, outgoing, headers, report):
    headers = {**headers, 'Content-Length': str(len(outgoing))}
    deadline = time.monotonic() + 900
    attempt = 0
    while True:
        offered = 0

        def chunks():
            nonlocal offered
            while offered < len(outgoing):
                start = offered
                offered = min(start + 32768, len(outgoing))
                yield outgoing[start:offered]

        stream = client.stream("POST", url, content=chunks(), headers=headers)
        try:
            response = stream.__enter__()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.WriteTimeout, httpx.WriteError) as error:
            report.setdefault("transport_failures", []).append({
                "type": type(error).__name__, "body_bytes_offered": offered, "body_bytes_total": len(outgoing)
            })
            # Once the final bytes have been offered the upstream outcome is ambiguous.
            if offered == len(outgoing) or time.monotonic() >= deadline:
                raise
            # No server can parse a complete JSON request from this prefix.
            # The robot stays idle while we reconnect, without repeating actions.
            time.sleep(min(2 ** min(attempt, 5), 30))
            attempt += 1
        else:
            try:
                yield response
            finally:
                stream.__exit__(None, None, None)
            return


class VisualTransport:
    def __init__(self, history, upstream, output, timeout=300):
        parsed = urlsplit(upstream)
        if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname == "127.0.0.1"):
            raise ValueError("Use HTTPS or a loopback-only acceptance provider")
        self.history, self.upstream = history, upstream.rstrip("/")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.prefix = "/" + uuid.uuid4().hex
        certificate = os.environ.get("CODEX_CA_CERTIFICATE") or os.environ.get("SSL_CERT_FILE")
        self.client = httpx.Client(verify=ssl.create_default_context(cafile=certificate),
                                   timeout=httpx.Timeout(timeout, connect=30, write=60), follow_redirects=False)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass  # No URL, headers, credentials or response body logging.

            def do_POST(self):
                if self.path != owner.prefix + "/responses":
                    self.send_error(404)
                    return
                identifier = uuid.uuid4().hex
                report = {"request_id":identifier, "started_unix":time.time()}
                started = time.perf_counter()
                prepared = False
                try:
                    if self.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("Local native compression must be disabled")
                    length = int(self.headers["Content-Length"])
                    if length < 1 or length > 256 * 1024 * 1024:
                        raise ValueError("Unexpected native request size")
                    incoming = self.rfile.read(length)
                    body = json.loads(incoming)
                    projection_start = time.perf_counter()
                    projected, projection, ticket = owner.history.project(body)
                    outgoing = json.dumps(projected, ensure_ascii=False, separators=(",", ":")).encode()
                    report.update(projection, native_bytes=len(incoming), sent_bytes=len(outgoing),
                                  native_sha256=sha(incoming), sent_sha256=sha(outgoing))
                    report["projection_seconds"] = time.perf_counter() - projection_start
                    (owner.output / (identifier + ".request.json")).write_bytes(outgoing)
                    drop = {"host", "content-length", "content-encoding", "connection", "transfer-encoding", "accept-encoding"}
                    headers = {k:v for k,v in self.headers.items() if k.lower() not in drop}
                    headers["Accept-Encoding"] = "identity"
                    upstream_start = time.perf_counter()
                    with inference_stream(owner.client, owner.upstream + "/responses", outgoing, headers, report) as response:
                        report["http_status"] = response.status_code
                        # Includes connect/upload/provider processing; not upload time alone.
                        report["upstream_headers_seconds"] = time.perf_counter() - upstream_start
                        self.send_response(response.status_code)
                        for k,v in response.headers.items():
                            if k.lower() in ("content-type", "x-request-id"):
                                self.send_header(k, v)
                        if response.status_code == 200 and "content-type" not in response.headers:
                            self.send_header("Content-Type", "text/event-stream" if body.get("stream") is True else "application/json")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        prepared = True
                        buffer = b""
                        event_data = []
                        completed = False
                        is_sse = body.get("stream") is True
                        report["stream_requested"] = is_sse
                        report["upstream_content_type"] = response.headers.get("content-type")
                        report["inference_completed"] = False
                        terminal = False
                        for chunk in response.iter_bytes():
                            report.setdefault("upstream_first_body_seconds", time.perf_counter() - upstream_start)
                            buffer += chunk
                            while is_sse and b"\n" in buffer:
                                line, buffer = buffer.split(b"\n", 1)
                                line = line.removesuffix(b"\r")
                                if line.startswith(b"data:"):
                                    event_data.append(line[5:].lstrip(b" "))
                                elif not line:
                                    # SSE dispatches only at the blank line. A data
                                    # line and its terminator can arrive in separate
                                    # HTTP chunks; closing between them truncates it.
                                    payload = b"\n".join(event_data)
                                    event_data.clear()
                                    try:
                                        event = json.loads(payload)
                                    except (ValueError, UnicodeDecodeError):
                                        continue
                                    if type(event) is dict and event.get("type") == "response.completed":
                                        completed = event.get("response", {}).get("status") == "completed"
                                        terminal = True
                                        report["completion_status"] = event.get("response", {}).get("status")
                                    elif type(event) is dict and event.get("type") in ("error", "response.failed", "response.incomplete"):
                                        completed = False
                                        terminal = True
                            if response.status_code == 200 and completed:
                                # Commit before the native client can observe completion and
                                # start another inference; HTTP EOF may arrive much later.
                                owner.history.completed(ticket)
                                report["inference_completed"] = True
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            if terminal:
                                break
                        if not is_sse:
                            try:
                                result = json.loads(buffer)
                                completed = type(result) is dict and result.get("status") == "completed"
                            except (ValueError, UnicodeDecodeError):
                                completed = False
                        if not is_sse and response.status_code == 200 and completed:
                            owner.history.completed(ticket)
                        report["inference_completed"] = response.status_code == 200 and completed
                except Exception as error:
                    report["error_type"] = type(error).__name__
                    if not prepared:
                        payload = b'{"error":{"message":"Visual history transport rejected or failed; inspect local evidence","type":"visual_history_error"}}'
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(payload)
                finally:
                    self.close_connection = True
                    report["finished_unix"] = time.time()
                    report["total_seconds"] = time.perf_counter() - started
                    (owner.output / (identifier + ".audit.json")).write_text(json.dumps(report, indent=2) + "\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}{self.prefix}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.client.close()
