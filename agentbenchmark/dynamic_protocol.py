"""Public task rules and explicit apparatus start, with no scene-truth reads."""
import json
from robotower.commands import validate_request
from .curling_rules import COMMON_RULES as CURLING_COMMON, RULES as CURLING_STROKES, stroke_mode
from .curling_rules import PER_PUCK_VERSION, PUSH_DISTANCE_VERSION, PUSH_INSTRUCTIONS, PUSH_RULES

RULES={
 'catch':'Hold the cup steady by its outer handle, then call start. Seven balls appear one at a time in random order: four green and three red. Catch green balls and keep them in the cup. A green ball reaching the table or collection tray is lost. Move aside to let red balls enter the tray. Leave the balls, chute and gate untouched. Each retained green ball earns one raw point and each incorrectly caught red ball costs one, with a floor of zero. Each released ball routed correctly earns 1/7 progress. Full success requires all four greens retained and all three reds in the tray without a mistaken catch.',
 'train':'The train moves around the track. Arm contact with its body stops the drive and counts as interference. It resumes from that position after contact ends. Load the three tabletop items into the empty teal tray and unload the three items from the orange tray into the pale receiving tray. Each set contains a block, a cylinder and a low cross. Handle cargo only. Keep the train and track clear. You may wait for another lap. Each distinct item in its correct final location earns one point, up to six.',
 'goalkeeper':'Hold the paddle, then call start to trigger the kick. Intercept the shot with the held paddle. The ball may rebound once off a side wall. You may approach the goal from above. Continuous gripper, arm or paddle contact with a post, rear crossbar or net for more than 0.3 s is a foul. Do not touch the ball by hand, operate the launcher, pin the ball or seal the goal. For a save the ball must leave the goal area toward the field after paddle contact. A ball entering the goal scores against you. Continuous ball-paddle contact over 0.3 s counts as trapping.',
 'curling':PUSH_INSTRUCTIONS['hand_only'] + PUSH_RULES,
 'carry':'Hold the outer handle of the shallow spoon and carry the ball around both barriers to the pale finish marker. Keep the ball in the spoon throughout, including at the finish. Do not grip, cover or guard it with the other hand or carry it with another object. Keep its center within 13 cm of the tabletop. Maintain the grasp after the spoon center leaves its rest. At the finish, hold the spoon clear of the table with the ball stable above the marker for at least 0.5 s.',
 'push':'Hold the pusher and push the orange slider to follow the slowly moving white frame. Do not grasp, lift or pin the slider. The inner edge of the painted line bounds the target and has no collision geometry. Timing starts at the first decision-phase contact between the held pusher and the slider. Earn one point per simulated second while the slider rests on the mat and its entire footprint lies inside. Timing resumes after full re-entry. Continue until the fixed interaction budget expires. The final observation interval earns no points.',
}


def public_task(task,budget,*,curling_mode=None,curling_score_version=None):
    from robotower.protocol import Episode
    Episode(budget)
    extra = {}
    if task == 'curling':
        mode = stroke_mode(curling_mode)
        extra = {'curling_stroke_mode': mode,
                 'protocol': 'curling-hand-v4' if mode == 'hand_only' else 'curling-strokes-v3'}
        if curling_score_version == PER_PUCK_VERSION:
            extra['rules'] = CURLING_STROKES[mode] + CURLING_COMMON
        elif curling_score_version in (None, PUSH_DISTANCE_VERSION):
            extra.update(score_version=PUSH_DISTANCE_VERSION, rules=PUSH_INSTRUCTIONS[mode] + PUSH_RULES)
        else:
            raise ValueError('Unknown public curling score version')
    return {'protocol':'tabletop-dynamic-development-v2','task':task,'rules':RULES[task], **extra,
        'budget':budget,'rule_status':'development; physical thresholds require native calibration',
        'interactions':('move, gripper, wait, observe, act, start, submit' if task in ('catch','goalkeeper')
                        else 'move, gripper, wait, observe, act, submit')
            +' and invalid requests each cost one interaction. Initial and action-attached observations are free. Allow for any required release, withdrawal and submission within the budget.',
        'termination':('The episode runs to the fixed budget. An early submit costs one invalid request. ' if task=='push' else 'You may submit early. The episode also ends when the budget runs out. ')+'The controller holds its final targets for at least 3 more seconds of physics observation. Further actions are disabled. This interval earns no slider tracking points.',
        'physics':'Physics advances in 0.004 s steps during actions and waits. By default it pauses between requests.',
        'observations':'You receive three unannotated RGB views, proprioception and public calibration. Object ground truth, contacts, hidden friction, future ball order and live scores are withheld.'}


def process_request(line,episode,execute,*,task):
    """Start does not inspect grasp truth or report whether the tool is held."""
    episode.begin();submitted=False
    try:
        request=json.loads(line)
        if task in ('catch','goalkeeper') and isinstance(request,dict) and request.get('op')=='start':
            if set(request)!={'op'}:raise ValueError('Unexpected start arguments')
        else:validate_request(request)
        if task=='push' and request.get('op')=='submit':
            raise ValueError('Push runs to the fixed interaction budget')
    except (ValueError,KeyError,TypeError,OverflowError):
        episode.finish();return {'executed':False,'error':'invalid_request'}
    try:
        op=request['op']
        if op in ('move','gripper','wait','act','start'):response=execute(request)
        elif op=='observe':response={}
        elif op=='submit':submitted=True;response={'executed':True}
        else:raise ValueError('Unknown operation')
    except Exception:
        episode.interrupt();raise
    episode.finish(submitted)
    return response
