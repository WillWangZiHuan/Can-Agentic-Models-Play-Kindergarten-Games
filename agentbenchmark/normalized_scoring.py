"""Primary four-model score. Its version and denominators are independent of the cohort."""
import math
import numpy as np

from .curling_rules import PER_PUCK_VERSION, PUSH_DISTANCE_VERSION, push_distance_score
from .geometry import corners
from .evaluation import domino_tilted
from .kraft_bag import mouth, opening_depth

from .tradeoff_peaks import VERSION, PEAK_VERSION, RUBRICS, apply_peak, decision_peak, rescale_open_tasks

LEGACY_VERSION = 'task100-v1'


def fraction(value):
    if not math.isfinite(value):
        raise ValueError('Non-finite normalized score evidence')
    return min(1., max(0., float(value)))


def score_v1(scene, trace, result, contacts, card):
    """Combine measured milestones and legal outcomes from the same audited episode."""
    task, p = scene.task, scene.parameters
    start, end = trace.frames[0], trace.frames[-1]
    early = card['process_credit']['points']
    stages = []
    per_puck = None
    def add(name, weight, measured, reference=1.):
        if reference <= 0 or not math.isfinite(reference):
            raise ValueError(f'Invalid reference for {task}/{name}')
        ratio = fraction(measured / reference)
        stages.append(dict(name=name, weight=weight, measured=float(measured), reference=float(reference),
                           points=weight * ratio if early else 0.))

    add('target_contact', 2, early >= 1)
    add('early_operation', 6, early == 2)
    c = card['components']
    raw, progress = card['raw_score'], card['progress']
    legal = not card['violations'] and not card['missing_success_evidence']
    full = False
    if task == 'tower':
        target = .105  # Native three-block calibration.
        bodies = scene.mapping()
        structures = [g for g in result['details']['components'] if g['eligible']]
        gain = 0.
        for g in structures:
            spans = [np.ptp(corners(bodies[n], end.poses[n])[:, 2]) for n in g['objects']
                     if n in contacts['settled_contact_supported']]
            if spans:
                gain = max(gain, g['height_m'] - max(spans))
        add('stable_build_in_zone', 12, raw > 0)
        add('height_above_one_piece', 15, gain, .070)
        add('stable_height_m', 65, progress, target)
        full = progress + 1e-6 >= target
    elif task == 'cantilever':
        add('support_connected_boards', 12, len(result['component']), 2)
        add('stable_overhang_m', 80, raw if legal else 0, p['target_overhang_m'])
        full = progress >= 1
    elif task == 'jenga':
        extracted = bool(result['rounds']) or (bool(result['incomplete_extraction']) and legal
                                               and result['collapse_tick'] is None)
        add('verified_extraction', 20, extracted)
        add('legal_rounds', 72, progress, 3)
        full = progress >= 3
    elif task == 'rods':
        add('removed_to_table', 24, len(result['removed']), p['initial_rods'])
        add('effective_rods', 68, progress)
        full = progress >= 1
    elif task == 'rocker':
        n = p['cargo_count']
        add('ever_on_deck', 22, len(result['ever_loaded']), n)
        add('retained_on_deck', 15, len(result['retained']), n)
        add('legal_retention', 55, progress)
        full = progress >= 1
    elif task == 'wipe':
        n = len(p['items'])
        add('staged', 12, len(contacts['staged_items']), n)
        add('cleaned', 38, result['clean_fraction'], .97)
        add('restored', 24, len(result['restored']), n)
        add('legal_clean_and_reset', 18, raw if legal else 0, .97)
        full = bool(card['complete'])
    elif task == 'grocery':
        n = len(p['items'])
        initial = opening_depth(mouth(scene, start), p['bag_inner_xy_m'][0])
        gap = p['minimum_open_gap_m'] - initial
        opened = contacts['hand_opened']
        opening = (contacts['maximum_finger_contact_gap_m'] - initial) / gap if gap > 0 else 0.
        add('opening_gain', 12, 1. if opened else opening)
        add('hand_opened', 10, opened)
        add('intact_entries', 32, len(c['intact_entered']), n)
        add('legal_lifted_goods', 38, len(c['intact_lifted']) if legal else 0, n)
        full = bool(card['complete'])
    elif task == 'sweep':
        n = len(p['debris'])
        add('in_held_pan', 32, c['collected_in_pan'], n)
        add('pan_to_bin', 20, len(contacts['pan_transferred_to_bin']), n)
        add('settled_in_bin', 40, c['disposed'] if legal else 0, n)
        full = bool(card['complete'])
    elif task == 'pedestal':
        slot = p['target_foot_xy_m']
        old = math.dist(end.poses['old_0'][:2], slot)-math.dist(start.poses['old_0'][:2], slot)
        before = math.dist(start.poses['new_0'][:2], slot)
        after = math.dist(end.poses['new_0'][:2], slot)
        add('old_foot_out_m', 18, old, .12)
        add('new_foot_seated_xy', 22, before-after, before-p['slot_tolerance_m'])
        add('replacement_load_time', 20, c['new_foot_loaded_fraction'] if after <= p['slot_tolerance_m'] else 0)
        add('stable_replacement', 32, progress)
        full = bool(card['complete'])
    elif task == 'rollers':
        add('supported_route', 34, result['route_fraction'] if legal else 0)
        add('whole_crate_in_goal', 18, legal and result['whole_crate_in_goal'])
        add('roller_reused', 16, bool(contacts['recycled']))
        add('released_delivery', 24, progress)
        full = bool(card['complete'])
    elif task == 'domino':
        cutoff = round(trace.decision_end/trace.dt)
        bad = set(p['initially_fallen'])
        fitted = bad - set(result['misplaced_repaired_tiles'])
        upright = sum(not domino_tilted(trace.frames[cutoff].poses[n], 10) for n in fitted)
        add('repaired_tiles', 26, upright, len(bad))
        add('ready_chain', 16, result['repair_ready'])
        add('verified_prefix', 34, c['ordered_prefix'] if legal else 0, c['chain_length'])
        add('legal_chain', 16, bool(card['complete']))
        full = bool(card['complete'])
    elif task == 'curling':
        n = len(p['pucks'])
        strokes = contacts['puck_strokes']
        if 'eligible_pucks' in result:
            valid = [v for v in result['pucks'] if v['puck'] in result['eligible_pucks']]
        else:
            valid = [v for v in result['pucks'] if strokes.get(v['puck']) == 1 and v['released'] and v['settled'] and legal]
        target = p['target_center_xy_m']
        advances = {}
        for puck in valid:
            before = math.dist(start.poses[puck['puck']][:2], target)
            advances[puck['puck']] = fraction((before-puck['distance_m']) / (before-p['target_radii_m'][-1]))
        if 'eligible_pucks' in result:
            per_puck = []
            for puck in result['pucks']:
                name = puck['puck']
                earned = bool(early) and name in advances
                per_puck.append(dict(puck=name, eligible=name in advances, strokes=strokes.get(name,0),
                                     distance_m=puck['distance_m'], ring_points=puck['score'],
                                     release_credit=15/n if earned else 0.,
                                     approach_credit=27*advances[name]/n if earned else 0.,
                                     ring_credit=50*puck['score']/(3*n) if earned else 0.))
        add('legal_releases', 15, len(valid), n)
        add('approach_to_outer_ring', 27, sum(advances.values()), n)
        add('legal_ring_points', 50, progress)
        full = progress >= 1
    elif task in ('catch', 'goalkeeper'):
        missing = set(card['missing_success_evidence'])
        armed = contacts['armed_with_tool']
        add('armed_with_tool', 12, armed)
        if task == 'catch':
            admissible = armed and all(v['rule']=='green_ball_dropped' for v in card['violations'])
            add('retained_green', 48, len(c['credited_green']) if admissible else 0, len(p['green']))
            add('correctly_routed_red', 32, len(c['credited_red']) if admissible else 0, len(p['balls'])-len(p['green']))
            full = progress >= 1
        else:
            hit = armed and contacts['paddle_contact_tick'] is not None and not card['violations']
            add('hit_after_launch', 30, hit)
            add('returned_to_field', 20, hit and 'no_return_after_paddle_contact' not in missing)
            add('legal_save', 30, progress)
            full = bool(card['complete'])
    elif task == 'train':
        add('lifted_cargo', 20, len(contacts['lifted_cargo']), result['total_cargo'])
        done = set(result['completed']) if legal else set()
        for group in ('load_cargo', 'unload_cargo'):
            add(group, 36, len(done.intersection(p[group])), len(p[group]))
        full = bool(card['complete'])
    elif task == 'carry':
        add('held_route', 52, contacts['held_route_fraction'])
        add('held_at_finish', 16, result['goal_retained'] and 'spoon_not_held_at_goal' not in card['missing_success_evidence'])
        add('legal_arrival', 24, progress)
        full = bool(card['complete'])
    elif task == 'push':
        add('pusher_hit_slider', 12, contacts['first_slider_push_tick'] is not None and not card['violations'])
        add('longest_inside_s', 20, c['longest_inside_seconds'] if legal else 0, 5)
        add('cumulative_inside_s', 60, progress, 35)
        full = progress >= 35
    else:
        ref = .70 * p['horizon_s']
        if task == 'mirror':
            add('held_time_s', 12, contacts['held_seconds'], ref)
            add('near_target_s', 20, contacts['near_seconds'], ref)
            add('on_target_s', 60, contacts['valid_seconds'] if legal else 0, ref)
        elif task == 'bins':
            add('one_or_both_after_adjustment_s', 28, contacts['near_seconds'] if legal else 0, ref)
            add('both_after_adjustment_s', 64, contacts['adjusted_valid_seconds'] if legal else 0, ref)
        elif task == 'pendulums':
            add('near_phase_s', 30, contacts['near_seconds'] if legal else 0, ref)
            add('in_phase_s', 62, contacts['valid_seconds'] if legal else 0, ref)
        else:
            raise ValueError(f'Unregistered normalized task {task}')
        seconds = contacts['adjusted_valid_seconds'] if task == 'bins' else contacts['valid_seconds']
        full = legal and seconds >= ref-1e-8

    if sum(s['weight'] for s in stages) != 100:
        raise ValueError(f'Weights do not sum to 100 for {task}')
    # An independently certified maximum can be achieved by a different valid manipulation.
    observed = sum(s['points'] for s in stages)
    completion = 100.-observed if full and early else 0.
    return dict(**({'per_puck':per_puck} if per_puck is not None else {}),
                version=LEGACY_VERSION, total=round(observed+completion, 2), maximum=100, stages=stages,
                completion_credit=completion)

def score_100(scene, trace, result, contacts, card, *, rows=None, version=None):
    revised = scene.task == 'curling' and 'eligible_pucks' in result
    if version is None:
        version = PUSH_DISTANCE_VERSION if scene.task == 'curling' else VERSION
    if version == PUSH_DISTANCE_VERSION:
        if scene.task != 'curling':
            raise ValueError('Push-distance scoring requires a curling episode')
        return push_distance_score(scene, trace, rows)
    if version == PER_PUCK_VERSION and not revised:
        raise ValueError('Per-puck score requires a per-puck adjudication')
    original = score_v1(scene, trace, result, contacts, card)
    if version == LEGACY_VERSION:
        return original
    if version not in (PEAK_VERSION, VERSION, PER_PUCK_VERSION):
        raise ValueError(f'Unknown score version {version}')
    evidence = None
    if scene.task in RUBRICS:
        if rows is None and card['process_credit']['points'] and scene.task != 'jenga':
            raise ValueError('Process peak requires the archived contact stream')
        evidence = decision_peak(scene, trace, result, contacts, card['process_credit'], rows)
    peak_score = apply_peak(original, scene, evidence)
    if version == PEAK_VERSION:
        return peak_score
    normalized = rescale_open_tasks(peak_score, scene)
    if version == PER_PUCK_VERSION:
        normalized['version'] = PER_PUCK_VERSION
    return normalized
