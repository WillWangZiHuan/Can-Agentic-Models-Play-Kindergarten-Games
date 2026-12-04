"""Prove payload bounds, exact image provenance, recall expiry and wire behavior."""
import base64
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

import httpx
import pytest

from robotower.visual_history import VisualHistory, image_nodes
from robotower.visual_transport import VisualTransport


def validate(raw):
    assert raw['isError'] is False
    assert len(raw['content']) == 7


def observation(root, step):
    blocks = [{'type':'text', 'text':json.dumps({'state':{'interactions':step}})}]
    for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        data = base64.b64encode(b'\x89PNG\r\n\x1a\n' + f'{step}:{camera}'.encode()).decode()
        blocks.extend([{'type':'text','text':camera}, {'type':'image','mimeType':'image/png','data':data}])
    raw = {'isError':False, 'content':blocks}
    path = root / f'{step}.json'
    path.write_text(json.dumps(raw))
    return raw, path


def item(raw):
    return {'type':'function_call_output', 'call_id':'example', 'output':[
        {'type':'input_image', 'image_url':'data:image/png;base64,' + b['data']}
        if b['type']=='image' else {'type':'input_text','text':b['text']} for b in raw['content']]}


@pytest.fixture
def history(tmp_path):
    archive = VisualHistory(tmp_path / 'archive', validate)
    a, pa = observation(tmp_path, 1)
    b, pb = observation(tmp_path, 2)
    archive.register(a, pa)
    archive.register(b, pb)
    body = {'model':'gpt-6-astra', 'input':[{'type':'reasoning','encrypted_content':'opaque-kept-exactly'},
        item(a), item(b)], 'reasoning':{'effort':'high'}}
    return archive, body, a, b


def test_latest_only_and_all_nonimage_values_unchanged(history):
    archive, body, a, b = history
    original = deepcopy(body)
    sent, report, _ = archive.project(body)
    assert len(list(image_nodes(sent))) == 3
    assert [n['image_url'] for n in image_nodes(sent)] == [n['image_url'] for n in image_nodes(item(b))]
    def values(value):
        if isinstance(value, dict):
            if value.get('type') == 'input_image' or value.get('text','').startswith('[Archived image:'):
                return
            for k,v in value.items():
                yield k
                yield from values(v)
        elif isinstance(value, list):
            for v in value: yield from values(v)
        else: yield value
    assert list(values(body)) == list(values(sent))
    assert body == original
    assert report['images_before'] == 6


def test_recall_exact_bytes_lasts_until_success_then_expires(history):
    archive, body, a, _ = history
    reply = archive.recall({'op':'observe','history_step':1,'camera':'cam_left_wrist'})
    assert reply['content'][1] == a['content'][4]
    first, _, ticket = archive.project(body)
    assert len(list(image_nodes(first))) == 4
    # A failed upload/stream has not consumed the recall.
    assert len(list(image_nodes(archive.project(body)[0]))) == 4
    # A concurrent later lookup survives completion of the earlier request.
    archive.recall({'op':'observe','history_step':1,'camera':'cam_head'})
    archive.completed(ticket)
    second, _, ticket2 = archive.project(body)
    assert len(list(image_nodes(second))) == 4
    archive.completed(ticket2)
    assert len(list(image_nodes(archive.project(body)[0]))) == 3


@pytest.mark.parametrize('lookup', [
    {'op':'observe','history_step':3,'camera':'cam_head'},
    {'op':'observe','history_step':1,'camera':'../../score.json'},
    {'op':'move','history_step':1,'camera':'cam_head'},
    {'op':'observe','history_step':True,'camera':'cam_head'},
    {'op':'observe','history_step':1,'camera':'cam_head','path':'/tmp/secret'},
])
def test_lookup_rejects_future_paths_and_actions(history, lookup):
    with pytest.raises(ValueError): history[0].recall(lookup)


def test_tampered_source_and_unknown_image_rejected(history):
    archive, body, _, _ = history
    path = Path(archive.frames[1]['cam_head']['source'])
    raw = json.loads(path.read_text())
    raw['content'][2]['data'] = base64.b64encode(b'altered').decode()
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='hash changed'):
        archive.recall({'op':'observe','history_step':1,'camera':'cam_head'})
    body['input'].append({'type':'message','content':[{'type':'input_image','image_url':'https://unknown/image'}]})
    with pytest.raises(ValueError, match='provenance'): archive.project(body)


def test_missing_latest_view_and_incremental_history_rejected(history):
    archive, body, _, _ = history
    del body['input'][-1]['output'][-1]
    with pytest.raises(ValueError, match='not rendered'): archive.project(body)
    with pytest.raises(ValueError, match='explicit HTTP'): archive.project({'previous_response_id':'unknown'})


def test_repeated_handoff_does_not_accumulate_latest(history):
    archive, body, _, b = history
    body['input'].extend([item(b)] * 20)
    assert len(list(image_nodes(archive.project(body)[0]))) == 3


def test_actual_http_projection_sse_and_no_credentials_persisted(history, tmp_path):
    archive, body, _, _ = history
    archive.recall({'op':'observe','history_step':1,'camera':'cam_head'})
    received = []
    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            assert self.path == '/v1/responses'
            assert self.headers['Authorization'] == 'Bearer TEST_PRIVATE_TOKEN'
            received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.end_headers()
            self.wfile.write(b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n')
    server = ThreadingHTTPServer(('127.0.0.1',0),Upstream)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    gateway = VisualTransport(archive, f'http://127.0.0.1:{server.server_port}/v1', tmp_path/'sent')
    try:
        url = gateway.start()
        response = httpx.post(url+'/responses',json=body,headers={'Authorization':'Bearer TEST_PRIVATE_TOKEN'},trust_env=False)
        assert response.status_code == 200 and 'response.completed' in response.text
        assert len(list(image_nodes(received[0]))) == 4
        assert not archive.pending
        for path in (tmp_path/'sent').glob('*'):
            assert 'TEST_PRIVATE_TOKEN' not in path.read_text()
        audit = json.loads(next((tmp_path/'sent').glob('*.audit.json')).read_text())
        assert audit['inference_completed']
        assert json.loads(next((tmp_path/'sent').glob('*.request.json')).read_text()) == received[0]
    finally:
        gateway.close(); server.shutdown(); server.server_close()


def test_recall_survives_client_restart(history):
    archive, body, _, _ = history
    archive.recall({'op':'observe','history_step':1,'camera':'cam_head'})
    restarted = VisualHistory(archive.output, validate)
    for rows in archive.frames.values():
        path = Path(next(iter(rows.values()))['source'])
        restarted.register(json.loads(path.read_text()), path)
    sent, _, ticket = restarted.project(body)
    assert len(list(image_nodes(sent))) == 4
    restarted.completed(ticket)
    assert not VisualHistory(archive.output, validate).pending


def test_identical_pixels_do_not_erase_required_camera_views(tmp_path):
    archive = VisualHistory(tmp_path/'archive', validate)
    raw, path = observation(tmp_path, 1)
    for index in (4, 6): raw['content'][index]['data'] = raw['content'][2]['data']
    path.write_text(json.dumps(raw)); archive.register(raw,path)
    body = {'input':[item(raw)]}
    assert len(list(image_nodes(archive.project(body)[0]))) == 3
    body['input'][0]['output'].pop()
    with pytest.raises(ValueError,match='not rendered'): archive.project(body)


def test_declared_demonstration_is_preserved_without_opening_unknown_images(history):
    archive, body, _, _ = history
    uri = 'data:image/png;base64,' + base64.b64encode(b'fixed-declared-demonstration').decode()
    archive.fixed = {uri}
    block = {'type':'input_image','image_url':uri,'detail':'original'}
    body['input'].insert(0, {'type':'message','role':'user','content':[block,deepcopy(block)]})
    projected, _, _ = archive.project(body)
    assert projected['input'][0] == body['input'][0]
    assert len(list(image_nodes(projected))) == 5


@pytest.mark.parametrize('link', ['previous_response_id', 'conversation'])
def test_server_side_history_cannot_bypass_projection(history, link):
    archive, body, _, _ = history
    body[link] = 'existing-server-history'
    with pytest.raises(ValueError, match='explicit HTTP history'):
        archive.project(body)



@pytest.mark.parametrize('status,content_type,payload,consumed', [
    (200, 'application/json', b'{"status":"completed"}', True),
    (200, 'application/json', b'{"status":"incomplete"}', False),
    (500, 'application/json', b'{"status":"completed"}', False),
    (200, 'text/event-stream', b'data: {"type":"response.incomplete","response":{"status":"incomplete"}}\n\n', False),
    (200, 'text/event-stream', b'data: {"type":"response.completed","response":{"status":"incomplete"}}\n\n', False),
    (200, 'text/event-stream', b'data: {"type":"response.created"}\n\ndata: {"type":"response.completed","response":{"status":"completed"}}\r\n\r\n', True),
])
def test_only_completed_http_inference_consumes_recall(history, tmp_path, status, content_type, payload, consumed):
    archive, body, _, _ = history
    archive.recall({'op':'observe','history_step':1,'camera':'cam_head'})
    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(status); self.send_header('Content-Type', content_type); self.end_headers()
            # Split an event across chunks, not just one convenient JSON write.
            for i in range(0, len(payload), 7):
                self.wfile.write(payload[i:i+7]); self.wfile.flush()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    gateway = VisualTransport(archive, f'http://127.0.0.1:{server.server_port}/v1', tmp_path/'sent')
    try:
        r = httpx.post(gateway.start()+'/responses', json=body, trust_env=False)
        assert r.content == payload and r.status_code == status
    finally:
        gateway.close(); server.shutdown(); server.server_close()
    assert bool(archive.pending) is not consumed
    audit = json.loads(next((tmp_path/'sent').glob('*.audit.json')).read_text())
    assert audit['inference_completed'] is consumed
    assert audit['total_seconds'] >= audit['projection_seconds'] >= 0
    assert audit['upstream_first_body_seconds'] >= audit['upstream_headers_seconds'] >= 0
