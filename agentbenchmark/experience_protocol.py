"""Public cross-episode material for the five-round curling pilot."""
import base64
import hashlib
import json
from pathlib import Path

VERSION = "public-practice-3-assessment-2-v1"
METHODS = ("reset", "notes", "notes_images")
LOOKUPS = 6


def load_json(path):
    return json.loads(path.read_text())


def practice_material(folder, include_images):
    """Derive the transfer packet exclusively from a verified practice episode."""
    receipt = load_json(folder / 'archive_verification.json')
    condition = load_json(folder / 'policy/condition.json')
    if not receipt['scored'] or receipt['task'] != 'curling' or condition['experience']['round'] not in (1, 2, 3):
        raise ValueError('Expected a scored practice round')
    submitted = []
    for path in (folder / 'policy/actions').glob('*.intent.json'):
        intent = load_json(path)
        if intent['request'].get('op') == 'submit' and intent['expected_interaction'] == receipt['interactions']:
            submitted.append(intent['request']['reason'])
    if len(submitted) != int(receipt['termination'] == 'submitted'):
        raise ValueError('Inconsistent submission')
    material = {'round': condition['experience']['round'], 'score': receipt['scorecard']['raw_score'],
                'note': submitted[0][:400] if submitted else ''}
    pictures = []
    if include_images:
        for step in (0, max(0, receipt['interactions'] - 1)):
            raw = load_json(folder / 'policy/visual/receipts' / f'{step:03}.json')
            label = next(i for i,b in enumerate(raw['content']) if b.get('text') == 'cam_head')
            picture = raw['content'][label + 1]
            payload = base64.b64decode(picture['data'], validate=True)
            pictures.append({'round': material['round'], 'step': step, 'camera': 'cam_head',
                             'data': picture['data'], 'sha256': hashlib.sha256(payload).hexdigest()})
    return material, pictures


def packet(spec):
    number, method = spec['round'], spec['method']
    if type(number) is not int or number not in range(1, 6) or method not in METHODS:
        raise ValueError('Invalid five-round assignment')
    if number <= 3 and method != 'notes_images':
        raise ValueError('Practice histories must be identical across assessment branches')
    expected = 0 if method == 'reset' else min(number - 1, 3)
    if len(spec['sources']) != expected:
        raise ValueError('Incorrect number of practice rounds')
    memory, images = [], []
    for prior, name in enumerate(spec['sources'], 1):
        row, pictures = practice_material(Path(name), method == 'notes_images')
        if row['round'] != prior:
            raise ValueError('Practice rounds must be ordered and distinct')
        memory.append(row)
        images.extend(pictures)
    instruction = (
        'This evaluation has five curling episodes. The first three are practice and each has its own score. '
        'Episodes 4 and 5 reset independently, use the same access to practice records and determine the assessment mean. Each episode permits one legal empty-gripper stroke per puck and up to 100 environment requests. '
        'Each action supplies three current views. You may request up to six individual historical images per episode. These lookups are counted separately while physics is paused. '
        'Use the reason field at practice submission to record a note. The first 400 characters are retained. Every episode starts a new session. '
        'Practice records can contain your notes, episode scores and head-camera images from the start and immediately before submission. Any such images appear only at the first decision. '
        f'This is episode {number} ({"practice" if number <= 3 else "assessment"}).'
    )
    if memory:
        instruction += '\nYour practice records (JSON) follow.\n' + json.dumps(memory, ensure_ascii=False)
    else:
        instruction += '\nThis episode starts with an empty practice record.'
    return instruction, images


def attach_review(body, images):
    if not images:
        return body
    initial = next(row for row in body['input'] if row.get('role') == 'user')
    for picture in images:
        initial['content'].extend([
            {'type':'input_text','text':f"Practice episode {picture['round']}, step {picture['step']}, head camera"},
            {'type':'input_image','image_url':'data:image/png;base64,'+picture['data']},
        ])
    return body
