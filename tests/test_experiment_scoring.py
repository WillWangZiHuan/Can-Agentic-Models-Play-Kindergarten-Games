import pytest
from agentbenchmark.dynamic_registry import NAMES, build
from agentbenchmark.experiment_scoring import progress_card


def evaluate(task, score, contacts, *, success=False, unit='fraction', **fields):
    return progress_card(build(task), dict(task=task, score=score, success=success, unit=unit, **fields),
                         dict(coverage_complete=True, violations=[], **contacts))


def test_dropped_green_only_loses_that_ball_and_whole_game_success():
    scene = build('catch')
    green = scene.parameters['green']
    balls = scene.parameters['balls']
    red = sorted(set(balls) - set(green))
    score = dict(task='catch', score=0, unit='green_balls_minus_red_errors', success=False,
                 released=balls, green_kept=green, red_caught=[])
    contacts = dict(coverage_complete=True, red_recovered=red,
                    violations=[dict(rule='green_ball_dropped', target=green[1])])
    card = progress_card(scene, score, contacts)
    assert card['progress'] == 6/7 and card['complete'] is False
    score['red_caught'] = [red[0]]
    assert progress_card(scene, score, contacts)['progress'] == 5/7
    score['released'] = [name for name in balls if name != red[1]]
    assert progress_card(scene, score, contacts)['progress'] == 4/7
    contacts['violations'].append(dict(rule='direct_hand_contact', target=green[0]))
    assert progress_card(scene, score, contacts)['progress'] == 0


def test_cleaning_and_sweeping_preserve_independent_work():
    card = evaluate('wipe', 0, {}, clean_fraction=.25, restored=[], cloth_released=True)
    assert card['progress'] == .125 and not card['complete']
    items = build('wipe').parameters['items']
    card = evaluate('wipe', 0, {}, clean_fraction=1., restored=items, cloth_released=False)
    assert card['progress'] == .875 and not card['complete']
    card = evaluate('wipe', 1, {}, clean_fraction=1., restored=items, cloth_released=True, success=True)
    assert card['progress'] == 1 and card['complete']
    pieces = build('sweep').parameters['debris']
    card = evaluate('sweep', 1, dict(pan_collected=pieces[:3], pan_transferred_to_bin=pieces[:1]), disposed=pieces[:1])
    assert card['progress'] == pytest.approx(4/24)


def test_sack_requires_observed_entry_and_intact_goods():
    contacts = dict(hand_opened=True, ever_entered_through_open_mouth=['eggs','can'], final_lift_seconds=0.)
    card = evaluate('grocery', 0, contacts, packed=[], egg_broken=True)
    assert card['progress'] == pytest.approx(2/11)
    contacts['hand_opened'] = False
    with pytest.raises(ValueError, match='order'):
        evaluate('grocery', 0, contacts, packed=[], egg_broken=True)


def test_regulation_counts_free_valid_seconds_and_open_tasks_have_no_success_cutoff():
    card = evaluate('pendulums', 9/18, dict(valid_seconds=9))
    assert card['progress'] == .5 and not card['complete']
    assert evaluate('tower', .103, {}, success=None, unit='m')['complete'] is None
    assert evaluate('cantilever', .119, {}, success=None, unit='m')['progress'] == pytest.approx(.119/.12)


def test_curling_requires_a_personal_stroke_before_awarding_ring_points():
    names = build('curling').parameters['pucks']
    landed = [dict(puck=n, score=2) for n in names]
    card = evaluate('curling', 6, dict(puck_strokes={names[0]:1, names[2]:1}), success=True, pucks=landed)
    assert card['progress'] == pytest.approx(4/9)
    assert card['components']['points_by_puck'] == [2,0,2]
    assert not card['complete']


def test_repaired_chain_without_valid_trigger_only_gets_the_repair_stage():
    contacts = dict(coverage_complete=True, violations=[], trigger_contact_observed=False)
    result = dict(task='domino', score=0, unit='success', repair_ready=True, triggered=False)
    card = progress_card(build('domino'), result, contacts)
    assert card['progress'] == .5 and not card['complete']


def test_archived_audit_cannot_validate_replaced_scene_and_trace(tmp_path):
    import hashlib
    import json
    from dataclasses import asdict
    from scripts.score_experiments import score_run

    def save(name, data):
        (tmp_path/name).write_text(json.dumps(data))

    required = ('native_started','native_trace','terminal_episode','trace_hash','score_recomputed')
    (tmp_path/'input').mkdir()
    scene = build('tower')
    save('input/task.json', asdict(scene))
    digest = hashlib.sha256((tmp_path/'input/task.json').read_bytes()).hexdigest()
    save('run_audit.json', dict(passed=True, checks=[dict(check=k, passed=True) for k in required]))
    save('launch.json', dict(task='tower', source_sha256={'input/task.json':digest}))
    save('episode.json', dict(status='submitted',recording_completed=True))
    save('score.json', dict(task='tower',trace_source='native_capture'))
    save('trace_manifest.json', dict(source='native_capture',trace_sha256='incorrect'))
    (tmp_path/'trace.json').write_text('replaced')
    with pytest.raises(ValueError, match='trace hash mismatch'):
        score_run(tmp_path)
    scene.parameters['seed'] = 177
    save('input/task.json', asdict(scene))
    with pytest.raises(ValueError, match='scene hash mismatch'):
        score_run(tmp_path)


def test_water_archive_roundoff_is_limited_to_diagnostic_volumes():
    from scripts.score_experiments import same_contact_reading
    remote=[0.,133.8749524952012]
    local=[0.,133.87495249520083]
    assert same_contact_reading('bins','spilled_ml',remote,local)
    assert not same_contact_reading('bins','spilled_ml',remote,[0.,133.874953])
    assert not same_contact_reading('bins','spilled_ml',remote,[local[1]])
    assert not same_contact_reading('bins','spilled_ml',remote,[0.,float('nan')])
    assert not same_contact_reading('bins','valid_seconds',2.120,2.124)


def test_scorecard_matches_recorded_episode_before_reporting(tmp_path):
    """Manufactured archive exercises metadata consistency, not physical performance."""
    import gzip
    import json
    from scripts.score_experiments import file_sha256, score_run
    from agentbenchmark.session import Session
    from test_session import PhysicsFixture

    def save(name, data):
        (tmp_path / name).write_text(json.dumps(data))

    backend = PhysicsFixture('rods', 3)
    session = Session(backend, tmp_path, 'native_capture', lambda reply: None)
    session.start()
    session.request('{"op":"submit","reason":"test fixture"}')
    session.close()
    (tmp_path / 'input').mkdir()
    save('input/task.json', backend.task_scene.to_dict())
    with gzip.open(tmp_path / 'contacts.jsonl.gz', 'wt') as stream:
        for row in backend.contacts:
            stream.write(json.dumps(row) + '\n')
    checks = ['native_started', 'native_trace', 'terminal_episode', 'trace_hash', 'score_recomputed']
    save('run_audit.json', dict(passed=True, checks=[dict(check=k, passed=True) for k in checks]))
    launch = dict(task='rods', seed=0, public_task={'budget': 3}, physics_dt=backend.dt,
                  source_sha256={'input/task.json': file_sha256(tmp_path / 'input/task.json')})
    save('launch.json', launch)
    assert score_run(tmp_path)['seed'] == 0
    episode = json.loads((tmp_path / 'episode.json').read_text())
    for filename, record, change in [
        ('launch.json', launch, {'seed': 1}),
        ('episode.json', episode, {'budget': 4}),
        ('episode.json', episode, {'unconfirmed_request': True}),
        ('episode.json', episode, {'status': 'budget_exhausted'}),
        ('episode.json', episode, {'physics_steps': 1}),
        ('score.json', json.loads((tmp_path / 'score.json').read_text()), {'termination': 'budget_exhausted'}),
    ]:
        save(filename, {**record, **change})
        with pytest.raises(ValueError):
            score_run(tmp_path)
        save(filename, record)
    (tmp_path / 'pending_request.json').touch()
    with pytest.raises(ValueError):
        score_run(tmp_path)


@pytest.mark.parametrize('task', sorted(NAMES))
def test_process_credit_idle_contact_and_task_milestone(task):
    from agentbenchmark.evaluation import Frame, Trace
    from agentbenchmark.geometry import quat, rotation
    from agentbenchmark.process_credit import RULES, process_credit, targets

    assert set(RULES) == set(NAMES)
    scene = build(task, 1001)
    objects = targets(scene)
    assert objects and objects <= scene.mapping().keys()
    preferred = {'jenga': 'jenga_01_1', 'pedestal': 'new_0', 'rollers': 'roller_0',
                 'grocery': 'milk', 'wipe': 'cloth'}
    target = preferred.get(task, sorted(objects)[0])
    pairs = [[target, 'robot:test/link7'], [target, 'robot:test/link8']]
    initial = {b.name: [*b.position, *b.q] for b in scene.bodies}
    pose = initial[target].copy()
    kind = RULES[task][2]
    contacts = dict(violations=[], rod_robot_penetrations={}, cleaned_cells=[0], pan_collected=['crumb_00'],
                    recycled=[], puck_strokes={target: 1})
    result = dict(rounds=[], pucks=[dict(puck=target, released=True, settled=True, distance_m=.10)])
    if kind == 'block_out':
        pose[0] += .03
    elif kind == 'rod_out':
        pose[:3] = pose[:3] - .03 * rotation(pose[3:])[:, 2]
    elif kind == 'foot':
        pose[:2] = scene.parameters['target_foot_xy_m']
    elif kind == 'upright':
        pose[3:] = scene.parameters['intact_poses'][target][3:]
    elif kind == 'turn':
        pose[3:] = quat((0, 1, 0), .2)
    else:
        pose[2] += .03
    final = {**initial, target: pose}
    if task == 'carry':
        ball = initial['ball_00'].copy()
        ball[2] += .03
        final['ball_00'] = ball
    trace = Trace([Frame(i*.01, initial if i < 6 else final, []) for i in range(7)], .06, .01, 'synthetic_fixture')
    rows = [dict(tick=i, monitor_ready=True, pairs=pairs if i > 0 else []) for i in range(7)]

    assert process_credit(scene, trace, rows, result, contacts)['points'] == 2
    assert process_credit(scene, trace, [dict(r, pairs=[]) for r in rows], result, contacts)['points'] == 0
    assert process_credit(scene, trace, [dict(r, pairs=pairs) for r in rows], result, contacts)['points'] == 0
    trace.decision_end = .02
    assert process_credit(scene, trace, rows, result, contacts)['points'] == 1


@pytest.mark.parametrize('task', sorted(NAMES))
def test_hundred_point_rubrics_use_real_reducer_fields_and_ignore_idle_physics(task):
    from agentbenchmark import challenge_evaluation, dynamic_contacts, household_evaluation
    from agentbenchmark import challenge_scenes, dynamic_scenes, household_scenes
    from agentbenchmark.contacts import audit_contacts
    from agentbenchmark.evaluation import evaluate as outcome
    from agentbenchmark.normalized_scoring import score_100
    from agentbenchmark.process_credit import process_credit
    from test_evaluation import trace

    scene = build(task, 1001)
    recording = trace(scene, decision=1, seconds=4, dt=.1)
    rows = [dict(tick=i, monitor_ready=True, pairs=[], events=[]) for i in range(len(recording.frames))]
    if task in challenge_scenes.NAMES:
        contacts = challenge_evaluation.audit(scene, recording, rows)
    elif task in dynamic_scenes.NAMES:
        contacts = dynamic_contacts.audit(scene, rows, recording, start_tick=None)
        if task in ('catch', 'goalkeeper'):
            contacts['armed_with_tool'] = False
    elif task in household_scenes.NAMES:
        contacts = household_evaluation.audit(scene, recording, rows)
    else:
        contacts = audit_contacts(scene, rows, len(rows), 10, dt=.1)
    result = outcome(scene, recording, contacts)
    card = progress_card(scene, result, contacts)
    card['process_credit'] = process_credit(scene, recording, rows, result, contacts)
    normalized = score_100(scene, recording, result, contacts, card, rows=rows)
    assert normalized['total'] == 0
    assert sum(s['weight'] for s in normalized['stages']) == normalized['maximum'] == 100


def test_hundred_point_score_increases_with_overhang_and_is_primary():
    from agentbenchmark.normalized_scoring import score_v1
    from agentbenchmark.tradeoff_peaks import apply_peak
    from scripts.score_experiments import main_score, task_score
    from test_evaluation import trace

    scene = build('cantilever')
    recording = trace(scene)
    scores = []
    for reach in (0., .03, .09, .12, .15):
        result = dict(task='cantilever', component=['wood_01'], score=reach, unit='m')
        contacts = dict(coverage_complete=True, violations=[])
        card = progress_card(scene, result, contacts)
        card['process_credit'] = {'points': 2}
        legacy = score_v1(scene, recording, result, contacts, card)
        details = apply_peak(legacy, scene, {'value':reach,'tick':1,'start_tick':0,'objects':['wood_01']})
        card['total_score'] = details['total']
        assert main_score(card) == (details['total'], 'points/100')
        assert task_score(card) == (reach*100, 'cm')
        assert sum(x['points'] for x in details['stages'])+details['completion_credit'] == pytest.approx(details['total'], abs=.0051)
        scores.append(details['total'])
    assert scores[0] == 14 and scores[3] < scores[4] < 100
    assert all(a < b for a,b in zip(scores,scores[1:]))

def test_tower_peak_requires_a_sustained_released_structure_in_zone():
    from agentbenchmark.evaluation import Frame, Trace
    from agentbenchmark.tradeoff_peaks import decision_peak
    scene = build('tower', 1001)
    boxes = [[[2,2,2],[3,3,3]]]
    frames, rows = [], []
    for tick in range(26):
        poses = {b.name:[*b.position,*b.q] for b in scene.bodies}
        # The four-frame tall stack is too brief; a held stack and a stack outside the zone also fail.
        x = .35 if tick >= 19 else 0.
        poses['block_0'] = [x,-.2,0.,1.,0.,0.,0.]
        z = .035 if 8 <= tick < 15 else .10
        poses['block_1'] = [x,-.2,z,1.,0.,0.,0.]
        pairs = [('table','block_0'),('block_0','block_1')]
        if tick < 8 or tick >= 15 and tick < 17:
            pairs.append(('robot:finger','block_0'))
        rows.append({'tick':tick,'pairs':pairs})
        frames.append(Frame(tick*.1,poses,boxes))
    evidence = decision_peak(scene,Trace(frames,2.5,.1,'synthetic_fixture'),{}, {'violations':[]},
                             {'points':2,'evidence':{'contact':{'tick':0}}},rows)
    assert evidence['value'] == pytest.approx(.07)
    assert evidence['start_tick'] == 8 and evidence['tick'] == 13


@pytest.mark.parametrize('task', ['tower', 'cantilever'])
def test_v3_separates_open_task_peak_and_finish(task):
    from agentbenchmark.tradeoff_peaks import RUBRICS, inventory_bound, rescale_open_tasks

    scene = build(task, 1001)
    terminal_name, _, peak_name, _ = RUBRICS[task]
    setup = [('stable_build_in_zone', 12), ('height_above_one_piece', 15)] if task == 'tower' else [('support_connected_boards', 12)]
    stages = [dict(name=name, weight=w, points=w) for name, w in [('target_contact', 2), ('early_operation', 6), *setup]]
    bound = inventory_bound(scene)
    reference = bound if task == 'tower' else sum(.16 / (2*k) for k in range(1, 11))
    finish = reference / 2
    card = {'version': 'task100-v2', 'stages': stages + [
        dict(name=peak_name, weight=30, measured=reference),
        dict(name=terminal_name, weight=35 if task == 'tower' else 50, measured=finish)]}
    new = rescale_open_tasks(card, scene)
    peak, terminal = new['stages'][-2:]
    ratio = 1 if task == 'tower' else .8
    assert (peak['weight'], terminal['weight']) == (30, 50)
    assert peak['points'] == pytest.approx(30 * ratio)
    assert terminal['points'] == pytest.approx(25 * ratio)
    assert new['total'] == pytest.approx(20 + 55 * ratio)
    assert new['completion_credit'] == 0 and new['version'] == 'task100-v3'
    assert card['version'] == 'task100-v2' and card['stages'][-1]['measured'] == finish
    for stage in card['stages'][-2:]:
        stage['measured'] = bound
    assert rescale_open_tasks(card, scene)['total'] == 100
