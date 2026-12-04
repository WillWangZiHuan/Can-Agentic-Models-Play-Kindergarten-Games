import json
import base64
import hashlib
from pathlib import Path

import pytest

from agentbenchmark.experience_protocol import packet, attach_review


def practice(tmp_path, number):
    """Small public-receipt fixture; images are identified by their payload hashes."""
    folder = tmp_path / str(number)
    def save(name, value):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    save('archive_verification.json', {'scored': True, 'task':'curling', 'termination':'submitted',
                        'interactions':3, 'scorecard':{'raw_score':2}})
    save('policy/condition.json', {'experience':{'round':number}})
    save('policy/actions/submit.intent.json', {'request':{'op':'submit','reason':'x'*420},'expected_interaction':3})
    for step in range(4):
        pic = base64.b64encode(f'{number}-{step}'.encode()).decode()
        save(f'policy/visual/receipts/{step:03}.json',{'content':[
            {'type':'text','text':'cam_head'}, {'type':'image','data':pic}]})
    return str(folder)


def test_exam_conditions_share_notes_and_only_receive_declared_practice_photos(tmp_path):
    sources = [practice(tmp_path,i) for i in (1,2,3)]
    notes, none = packet({'round':4, 'method':'notes','sources':sources})
    text, images = packet({'round':4, 'method':'notes_images','sources':sources})
    assert notes == text and not none
    assert 'x'*400 in notes and 'x'*401 not in notes
    assert [p['step'] for p in images] == [0,2]*3
    assert images[-1]['sha256'] == hashlib.sha256(b'3-2').hexdigest()
    projected = attach_review({'input':[{'role':'user','content':[]}]},images)
    assert len(projected['input'][0]['content']) == 12
    reset, no_images = packet({'round':4,'method':'reset','sources':[]})
    assert not no_images and 'x'*400 not in reset
    with pytest.raises(ValueError):
        packet({'round':5,'method':'reset','sources':sources})
    with pytest.raises(ValueError):
        packet({'round':5,'method':'notes','sources':[sources[0],sources[1],practice(tmp_path,4)]})
    with pytest.raises(ValueError):
        packet({'round':4,'method':'notes','sources':list(reversed(sources))})
