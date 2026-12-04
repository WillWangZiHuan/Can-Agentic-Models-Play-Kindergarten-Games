"""Public household instructions; no object truth or changing scores."""
RULES={
 'wipe':'Move the cup, plate and spoon to the front tray. Hold the folded cloth against the table and move it to wipe the stains, including those hidden by dishes. Hovering and static contact do not clean. Return each item to its original position, restore the cup and spoon handle orientations, and leave the plate face up. Keep all dishes on the table. Release the items and cloth and withdraw both arms. Scoring combines area cleaned with the fraction of items staged and restored.',
 'grocery':'Open the handleless kraft bag and unfold both side gussets. Pack the milk carton, can, pasta box, apple and egg carton through the opening. Plan their order, orientation and layers to fit the available space and protect the eggs from crushing or drops. Pinch the upper rim and lift the bottom at least 7 cm above the table. Keep the bag upright and stable for at least 1 s and continue holding the rim at the end. Fingers contacting the rim may also touch the upper paper above the groceries. Do not support the contents or bottom. Each intact item fully retained after the lift scores one, up to five. The creases partly retain their shape after opening and the mouth can close when squeezed.',
 'sweep':'Hold the brush and dustpan by their handles, one in each hand. Keep the pan lip near the table, sweep the 12 pieces into the pan and tip them into the bin on the right. The held bristles may push through other pieces. Subsequent contacts and continuous motion toward the pan must be traceable to the brush force. Keep arms and grippers clear of the debris and bin. You may collect missed pieces again. Each piece collected with the held pan and left stable in the bin scores one. Debris on the floor earns zero.'}


def public_task(task,budget):
    from robotower.protocol import Episode
    Episode(budget)
    return {'protocol':'tabletop-household-development-v1','task':task,'rules':RULES[task],
        'budget':budget,'rule_status':'development; physical thresholds require native calibration',
        'interactions':'Each move, gripper, act, wait, observe, submit or invalid request costs one interaction. Initial and action-attached observations are free.',
        'termination':'You may submit early or use the full budget. The controller holds its targets for 3 more seconds of observation with no new actions.',
        'physics':('Each public step lasts 0.004 s and uses four 0.001 s contact substeps. By default physics pauses between requests.'
                   if task=='grocery' else 'The physics step is 0.004 s. By default physics pauses between requests.'),
        'observations':'You receive three RGB views, proprioception and public calibration. The evaluator withholds object ground truth, contacts, stain counts, numeric damage and live scores. Stain removal and egg carton damage are visible in the images.'}
