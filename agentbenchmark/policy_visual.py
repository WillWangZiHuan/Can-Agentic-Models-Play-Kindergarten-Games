"""Strict AgentBenchmark observations with the unchanged RoboTower visual archive."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import certifi
from PIL import Image
from robotower.observation_base import CAMERAS, require, keys
from robotower.visual_history import VisualHistory
from .visual_transport import VisualTransport
from .observation import validate, model_text


def validate_content(raw, task, *, curling_mode=None):
    keys(raw, ('content',), ('isError',))
    require(raw.get('isError',False) is False)
    blocks=raw['content']
    require(type(blocks) is list and len(blocks)==7)
    keys(blocks[0],('type','text')); require(blocks[0]['type']=='text')
    public=json.loads(blocks[0]['text'])
    require('images' not in public)
    validate({**public,'images':{c:c+'.png' for c in CAMERAS}},task,100,curling_mode=curling_mode)
    for i,camera in enumerate(CAMERAS):
        label,picture=blocks[2*i+1:2*i+3]
        keys(label,('type','text')); require(label=={'type':'text','text':camera})
        keys(picture,('type','mimeType','data'))
        require(picture['type']=='image' and picture['mimeType']=='image/png')
        data=base64.b64decode(picture['data'],validate=True)
        with Image.open(BytesIO(data)) as image:
            require(image.format=='PNG' and image.size==(640,480) and image.mode=='RGB')
            image.verify()
    return raw


class VisualSession:
    def __init__(self, output, image_root, task):
        self.output=Path(output).resolve();self.output.mkdir(parents=True,exist_ok=False)
        self.image_root=Path(image_root).resolve();self.task=task
        self.history=VisualHistory(self.output/'archive',lambda raw:validate_content(raw,task))
        self.receipts=self.output/'receipts';self.receipts.mkdir()
        self.terminal=False

    def observation(self, packet):
        validate(packet,self.task,100)
        step=packet['state']['interactions']
        require(not self.terminal and step==self.history.latest+1)
        require((step==0)==(packet['event']=='ready'))
        raw={'content':[{'type':'text','text':model_text(packet,self.task,100)}]}
        for camera in CAMERAS:
            path=Path(packet['images'][camera]).resolve()
            require(path.is_relative_to(self.image_root))
            raw['content'] += [{'type':'text','text':camera},
                {'type':'image','mimeType':'image/png','data':base64.b64encode(path.read_bytes()).decode()}]
        validate_content(raw,self.task)
        source=self.receipts/f'{step:03d}.json'
        source.write_text(json.dumps(raw,ensure_ascii=False,allow_nan=False))
        self.history.register(raw,source)
        self.terminal=packet['state']['status']!='running'
        return raw

    def recall(self,request):
        return self.history.recall(request)

    def transport(self,upstream,timeout=900):
        # Configure the host trust store without changing the pinned foundation.
        # Explicit operator SSL_CERT_FILE / CODEX_CA_CERTIFICATE settings win.
        os.environ.setdefault('SSL_CERT_FILE',certifi.where())
        return VisualTransport(self.history,upstream,self.output/'sent',timeout=timeout)
