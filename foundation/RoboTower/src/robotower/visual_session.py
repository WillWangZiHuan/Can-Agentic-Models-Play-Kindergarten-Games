"""Pilot wire observations -> immutable RGB archive -> bounded model transport.

The trusted host owns this object. Expose only recall to a model, never paths or
the instance itself. Physical calls remain the existing sequential JSONL channel.
"""
import base64
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from robotower.observation import IMAGE_LABELS, model_text, validate, validate_mcp
from robotower.visual_history import VisualHistory


def content_items(raw):
    return [({'type': 'input_text', 'text': block['text']} if block['type'] == 'text'
             else {'type': 'input_image', 'image_url': 'data:image/png;base64,' + block['data']})
            for block in raw['content']]


class VisualSession:
    def __init__(self, output, image_root):
        self.output = Path(output).resolve()
        # Fresh episodes only. Reopening a directory must not silently mix runs.
        self.output.mkdir(parents=True, exist_ok=False)
        self.image_root = Path(image_root).resolve()
        self.history = VisualHistory(self.output / 'archive', validate_mcp)
        self.receipts = self.output / 'receipts'
        self.receipts.mkdir()
        self.terminal = False

    def observation(self, packet):
        """Accept only a validated simulator reply; preserve original PNG bytes."""
        validate(packet, wire=True)
        if self.terminal:
            raise ValueError('Episode is terminal')
        state = packet['state']
        step = state['interactions']
        if type(step) is not int or not 0 <= step <= 100:
            raise ValueError('Invalid pilot interaction counter')
        if self.history.latest == -1:
            if packet['event'] != 'ready' or step != 0 or state['status'] != 'running':
                raise ValueError('A fresh session requires its initial ready observation')
        elif packet['event'] == 'ready' or step != self.history.latest + 1:
            raise ValueError('Observations must follow sequential robot requests')
        raw = {'isError': False, 'content': [{'type': 'text', 'text': model_text(packet)}]}
        for camera in IMAGE_LABELS:
            path = Path(packet['images'][camera]).resolve()
            if not path.is_relative_to(self.image_root):
                raise ValueError('Sensor path is outside this episode')
            data = path.read_bytes()
            with Image.open(BytesIO(data)) as image:
                if image.format != 'PNG' or image.size != (640, 480) or image.mode not in ('RGB', 'RGBA'):
                    raise ValueError('Expected original 640x480 RGB PNG')
                image.verify()
            raw['content'].extend([{'type': 'text', 'text': camera},
                {'type': 'image', 'mimeType': 'image/png', 'data': base64.b64encode(data).decode()}])
        validate_mcp(raw)
        source = self.receipts / f'{step:03d}.json'
        with source.open('x') as stream:
            json.dump(raw, stream, ensure_ascii=False, allow_nan=False)
        self.history.register(raw, source)
        self.terminal = state['status'] != 'running'
        return content_items(raw)

    def recall(self, request):
        """Read-only: this method has no simulator handle or physical callback."""
        return content_items(self.history.recall(request))

    def transport(self, upstream, timeout=300):
        """Return a loopback gateway; start/close it around the model client."""
        if self.history.latest < 0:
            raise ValueError("Register the initial observation before inference")
        from robotower.visual_transport import VisualTransport
        return VisualTransport(self.history, upstream, self.output / 'sent', timeout=timeout)
