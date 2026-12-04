"""Current pilot wire -> archive -> actual HTTP body, without a model or GPU."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import httpx
from PIL import Image
import pytest

from robotower.visual_session import VisualSession
from robotower.visual_history import image_nodes
from robotower.observation import BoundaryError
from test_boundary import response


def packet(root, step):
    value = deepcopy(response())
    value['state'].update(interactions=step, remaining_budget=100-step)
    if step: value['event'] = 'result'
    for i, camera in enumerate(value['images']):
        path = root / f'{step}_{camera}.png'
        Image.new('RGB', (640,480), (step, i, 42)).save(path)
        value['images'][camera] = str(path)
    return value


def test_pilot_wire_to_bounded_http_and_readonly_recall(tmp_path):
    images = tmp_path/'sensor'; images.mkdir()
    session = VisualSession(tmp_path/'policy', images)
    history = []
    for step in range(3):
        history.append({'role': 'user', 'content': session.observation(packet(images, step))})
    raw = deepcopy(history)
    history.append({'role': 'user', 'content': session.recall({'op':'observe','history_step':0,'camera':'cam_head'})})
    assert session.history.latest == 2  # recall did not observe or spend a step
    received = []
    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()
            self.wfile.write(b'{"status":"completed","output":[]}')
    server = ThreadingHTTPServer(('127.0.0.1',0),Upstream)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    gateway = session.transport(f'http://127.0.0.1:{server.server_port}/v1')
    try:
        url = gateway.start() + '/responses'
        for expected in (4, 3):
            r = httpx.post(url, json={'model':'local-acceptance-only','store':False,'input':history}, trust_env=False)
            assert r.status_code == 200
            assert len(list(image_nodes(received[-1]))) == expected
    finally:
        gateway.close(); server.shutdown(); server.server_close()
    assert history[:3] == raw  # projection never destroys source history
    wire = json.dumps(received)
    assert str(tmp_path) not in wire
    assert 'peak_height_m' not in wire and 'submission_height_m' not in wire
    assert len(list(session.receipts.glob('*.json'))) == 3
    assert len(list((session.output/'sent').glob('*.request.json'))) == 2
    assert session.history.latest == 2 and not session.history.pending


def test_wrong_contract_files_and_episode_mixing_rejected(tmp_path):
    images=tmp_path/'images';images.mkdir()
    session=VisualSession(tmp_path/'policy', images)
    value=packet(images,0)
    bad=deepcopy(value);bad['state']['objects']={'hidden':1}
    with pytest.raises(BoundaryError):session.observation(bad)
    bad=deepcopy(value);bad['images']['cam_head']=str(tmp_path/'score.png')
    with pytest.raises(ValueError, match='outside'):session.observation(bad)
    session.observation(value)
    with pytest.raises(ValueError,match='sequential'):session.observation(value)
    with pytest.raises(ValueError,match='sequential'):session.observation(packet(images,2))
    with pytest.raises(FileExistsError):VisualSession(tmp_path/'policy', images)
    for lookup in ({'op':'observe','history_step':1,'camera':'cam_head'},
                   {'op':'observe','history_step':0,'camera':'../../score.json'}):
        with pytest.raises(ValueError):session.recall(lookup)


def test_no_initial_observation_cannot_start_transport(tmp_path):
    session = VisualSession(tmp_path/'policy', tmp_path)
    with pytest.raises(ValueError, match='initial observation'):
        session.transport('http://127.0.0.1:1/v1')
