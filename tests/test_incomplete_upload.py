"""An outage during image upload may be retried only before a complete request was offered."""
from contextlib import contextmanager

import httpx
import pytest
from agentbenchmark.visual_transport import inference_stream


class Upload:
    def __init__(self, failures, *, complete=False):
        self.failures = failures
        self.complete = complete
        self.calls = 0

    @contextmanager
    def stream(self, method, url, *, content, headers):
        self.calls += 1
        if self.calls <= self.failures:
            if self.complete:
                list(content)
            else:
                next(content)
            raise httpx.WriteTimeout('simulated disconnect')
        assert sum(map(len,content)) == int(headers['Content-Length'])
        yield 'accepted'


def test_proven_partial_upload_recovers_after_repeated_outage(monkeypatch):
    monkeypatch.setattr('agentbenchmark.visual_transport.time.sleep',lambda _:None)
    client=Upload(5)
    report={}
    with inference_stream(client,'https://example.invalid',b'x'*70000,{},report) as response:
        assert response=='accepted'
    assert client.calls==6
    assert all(e['body_bytes_offered']==32768 for e in report['transport_failures'])


def test_ambiguous_complete_upload_never_retried():
    client=Upload(1,complete=True)
    with pytest.raises(httpx.WriteTimeout):
        with inference_stream(client,'https://example.invalid',b'x'*70000,{},{}):
            pytest.fail('no response')
    assert client.calls==1
