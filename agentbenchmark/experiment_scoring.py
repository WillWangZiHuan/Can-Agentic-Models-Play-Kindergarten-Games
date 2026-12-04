"""Experiment-level outcome and partial credit for a finished, audited episode."""
import math

PROTOCOL = 'kindergarten-outcomes-2026-11-21-v3'


def progress_card(scene, result, contacts, *, ordered_prefix=None):
    """Read evaluator evidence. Callers handle provenance and run integrity."""
    task = scene.task
    p = scene.parameters
    if result['task'] != task or contacts['coverage_complete'] is not True:
        raise ValueError('Score and complete contact evidence must describe the same task')
    raw = result['score']
    if not math.isfinite(raw) or raw < 0:
        raise ValueError('Invalid outcome score')
    success = result.get('success')
    value, unit, components = raw, result['unit'], {}
    violations = contacts['violations']
    missing = contacts.get('missing_success_evidence', [])
    forbidden = {v['rule'] for v in violations}
    if task == 'tower':
        components['stable_height_m'] = raw
        if 'peak_height_m' in result:
            components.update(peak_height_m=result['peak_height_m'],peak_physics_step=result['peak_physics_step'])
    elif task == 'jenga':
        cutoff=result.get('collapse_tick')
        live=[v for v in violations if cutoff is None or v['tick']<=cutoff]
        forbidden={v['rule'] for v in live}
        states=result['violations']
        forbidden.update(set(states)-{'tower_toppled'})
        violations=[*live,*({'rule':rule,'source':'state'} for rule in states)]
        components.update(completed_rounds=raw,confirmed_placements=result['rounds'],
                          incomplete_extraction=result['incomplete_extraction'],collapse_tick=cutoff,
                          contacts_after_collapse=len(contacts['violations'])-len(live))
    elif task == 'cantilever':
        target = p['target_overhang_m']
        value, unit = min(raw / target, 1.), 'fraction'
        success = bool(raw >= target)
        components.update(stable_overhang_m=raw, target_m=target)
    elif task == 'rods':
        value, unit = raw / p['initial_rods'], 'fraction'
        components.update(removed=len(result['removed']), balls_lost=len(result['lost']),
                          initial_rods=p['initial_rods'],initial_balls=p['initial_balls'],
                          removed_rods=result['removed'],lost_balls=result['lost'],eligible=result['eligible'],
                          extracted_off_table=result['extracted_off_table'],excluded_for_penetration=result['excluded_for_penetration'])
    elif task == 'rocker':
        value, unit = raw / p['cargo_count'], 'fraction'
        components['retained'] = len(result['retained'])
    elif task == 'domino':
        size = len(p['order'])
        ready = bool(result['repair_ready'])
        success = bool(raw)
        if 'contact_verified_prefix' in result:
            ordered_prefix = result['contact_verified_prefix']
        if ordered_prefix is None:
            if ready and not success and result['triggered'] and contacts['trigger_contact_observed']:
                raise ValueError('Read the trace to determine the ordered propagation prefix')
            ordered_prefix = size if success else 0
        if not 0 <= ordered_prefix <= size:
            raise ValueError('Propagation prefix outside the chain')
        propagated = ordered_prefix if ready and contacts['trigger_contact_observed'] else 0
        value, unit = (int(ready) + propagated / size) / 2, 'fraction'
        components.update(repair_ready=ready, ordered_prefix=propagated, chain_length=size)
    elif task == 'catch':
        from .dynamic_evaluation import credited_green_balls
        dropped = {v['target'] for v in violations if v['rule'] == 'green_ball_dropped'}
        released = set(result['released'])
        retained = credited_green_balls(result, dropped)
        red = set(p['balls']) - set(p['green'])
        caught = set(result['red_caught'])
        recovered = set(contacts['red_recovered'])
        routed_red = (red & released & recovered) - caught
        value, unit = (len(retained) + len(routed_red)) / len(p['balls']), 'fraction'
        components.update(retained_green=len(retained), dropped_green=len(dropped), caught_red=len(caught),
                          red_recovered=sorted(recovered), red_not_recovered=sorted(red-recovered),
                          credited_green=sorted(retained), credited_red=sorted(routed_red), total_balls=len(p['balls']))
        # A lost ball fails the whole-game objective. Other legal catches still count.
        forbidden.discard('green_ball_dropped')
        if dropped:
            success = False
    elif task == 'curling':
        if 'eligible_pucks' in result:
            # The native reduction already applied puck-specific and global exclusions.
            forbidden.clear()
            components['eligible_pucks']=result['eligible_pucks']
        strokes = contacts['puck_strokes']
        points = [x['score'] if strokes.get(x['puck'], 0) == 1 else 0 for x in result['pucks']]
        value, unit = sum(points) / (3 * len(p['pucks'])), 'fraction'
        success = all(x > 0 for x in points) and len(points) == len(p['pucks'])
        components.update(points_by_puck=points, strokes=strokes)
        if 'stroke_mode' in p:
            components['stroke_mode'] = p['stroke_mode']
    elif task == 'train':
        value, unit = raw / result['total_cargo'], 'fraction'
        components['completed'] = result['completed']
    elif task in ('goalkeeper', 'carry'):
        value, unit = raw, 'fraction'
    elif task == 'push':
        components.update(inside_seconds=result['inside_seconds'], decision_seconds=result['decision_seconds'],
                          inside_fraction=result['inside_fraction'], longest_inside_seconds=result['longest_inside_seconds'])
    elif task == 'wipe':
        clean = result['clean_fraction']
        restored = set(result['restored'])
        packed_away = restored == set(p['items']) and result['cloth_released']
        reset_fraction = (len(restored) + int(packed_away)) / (len(p['items']) + 1)
        value, unit = (clean + reset_fraction) / 2, 'fraction'
        components.update(clean_fraction=clean, restored_fraction=len(restored)/len(p['items']),
                          cloth_released=result['cloth_released'], table_reset_fraction=reset_fraction)
    elif task == 'grocery':
        if 'rim_nodes' not in p:
            raise ValueError('A handled-bag episode cannot evaluate the folding-sack task')
        opened = contacts['hand_opened']
        goods = set(p['items'])
        intact = goods - ({'eggs'} if result['egg_broken'] else set())
        entered = set(contacts['ever_entered_through_open_mouth']) & intact
        lifted = set(result['packed']) & intact
        if not lifted <= entered or ((entered or lifted) and not opened):
            raise ValueError('Item credit requires verified opening, entry and lift in order')
        value, unit = (int(opened) + len(entered) + len(lifted)) / (1 + 2 * len(goods)), 'fraction'
        components.update(hand_opened=opened, intact_entered=sorted(entered), intact_lifted=sorted(lifted),
                          final_lift_seconds=contacts['final_lift_seconds'], egg_broken=result['egg_broken'])
    elif task == 'sweep':
        pan = set(contacts['pan_collected'])
        if 'pan_transferred_to_bin' not in contacts:
            raise ValueError('Replay the sweep contacts to verify pan-to-bin transfers')
        transferred = set(contacts['pan_transferred_to_bin'])
        terminal = set(result['disposed'])
        if not (terminal | transferred) <= pan:
            raise ValueError('Disposal requires prior collection in the held pan')
        disposed = transferred & terminal
        value, unit = (len(pan) + len(disposed)) / (2 * len(p['debris'])), 'fraction'
        success = disposed == set(p['debris'])
        components.update(collected_in_pan=len(pan), disposed=len(disposed))
    elif task == 'pedestal':
        if 'retained_feet' not in p:
            raise ValueError('Expected the four-foot task with a single replacement')
        unit = 'fraction'
        components.update(new_supports=contacts['new_supports'], new_foot_mean_upward_force_N=contacts['new_foot_mean_upward_force_N'])
        components['new_foot_loaded_fraction']=contacts['new_foot_loaded_fraction']
    elif task == 'rollers':
        if 'bollard' in scene.mapping():
            raise ValueError('Expected the unobstructed roller course')
        unit = 'fraction'
        recycled=contacts['recycled']
        value=(result['route_fraction'] + int(result['whole_crate_in_goal']) + int(bool(recycled)))/3 if result['released'] else 0.
        components.update(route_fraction=result['route_fraction'],whole_crate_in_goal=result['whole_crate_in_goal'],
                          released=result['released'],recycled=recycled)
    elif task in ('mirror', 'bins', 'pendulums'):
        if task == 'bins' and 'tank_width_m' not in p:
            raise ValueError('Expected the single-lever water task')
        if task == 'pendulums' and 'reference_amplitude_rad' not in p:
            raise ValueError('Expected the pendulum with an independent reference')
        unit = 'fraction'
        components.update(valid_seconds=contacts['valid_seconds'], horizon_seconds=p['horizon_s'])
        if task=='bins':
            components.update(centered_valid_seconds=contacts['centered_valid_seconds'],
                              seconds_over_centered=contacts['seconds_over_centered'])
    else:
        raise ValueError(f'Unregistered task {task}')
    if forbidden or missing:
        value = 0
        if success is not None:
            success = False
    if unit == 'fraction' and not 0 <= value <= 1 + 1e-9:
        raise ValueError(f'Progress outside [0, 1] for {task}')
    return dict(protocol=PROTOCOL, task=task, raw_score=raw, raw_unit=result['unit'],
                complete=success, progress=value, progress_unit=unit, components=components,
                violations=violations, missing_success_evidence=missing)
