"""Public development rules. This module never reads a scene or evaluator."""
from robotower.protocol import Episode, process_request

VERSION = "tabletop-development-v1"
TASK_RULES = {
    "tower": "Build the tallest freestanding structure possible in the marked zone near the arms at the center of the table. Move materials in from around the zone. Only connected structures whose entire horizontal projection lies inside the zone qualify. Both arms may cooperate and temporarily support materials. Release them and withdraw before submission. The score is the stable height after settling. The peak height of any material during decisions, including held, airborne or out-of-zone material, is recorded separately.",
    "jenga": "Remove one block below the highest complete layer and place it in an open position on top, preserving alternating layers and tower stability. Move one block at a time. Do not support the other blocks with the second hand or a tool. Each legal completed turn earns one point.",
    "cantilever": "Extend a cantilever from the fixed starting board toward the line 12 cm beyond its outer edge. The blocks are free rigid bodies. Both arms may support them temporarily. Release and withdraw before submission. Score the stable horizontal extension beyond the starting edge, without support from the table outside it.",
    "rods": "Withdraw rods from the crossed lattice in the transparent cylinder while retaining the balls. Lay rods on the table. Other settled rods may support them. Ordinary grasps, glancing contact and blocking are allowed. A rod off the table or deeply intersecting the arm is ineligible individually. Deep intersection on the same part means penetration over half its local radius for at least 40 ms, or over its diameter in a single step. Never manipulate or support a ball directly. The final score is the number of distinct fully removed, stably supported rods times the fraction of balls retained through the end of observation. Reinsertion and repeated removal earn no extra credit.",
    "rocker": "Load cargo onto the passive rocking platform without holding the platform. Release and withdraw both arms. Each item still stable on the platform at the end scores one.",
    "domino": "Stand the fallen tiles back up at their breaks in the S-shaped chain of 20 dominoes. Preserve spacing and orientation through the bends and leave standing tiles undisturbed. Withdraw and submit. The evaluator triggers only the first domino to measure propagation.",
}


def public_task(task, budget, *, curling_mode=None, curling_score_version=None):
    from .challenge_scenes import RULES as CHALLENGE_RULES, REGULATION
    if task in CHALLENGE_RULES:
        Episode(budget)
        timing = ('Scoring covers 18 s of decision-phase physics from the initial observation. Time remaining after early submission earns zero.'
                  if task in REGULATION else 'You may submit early. Three more seconds of physics test independent stability.')
        return dict(protocol=VERSION,task=task,budget=budget,rules=CHALLENGE_RULES[task],
                    termination=timing,physics='Each step lasts 0.004 s. By default physics pauses between requests.',
                    observations='Three RGB views, joint feedback and public calibration.')
    from .household_protocol import RULES as HOUSEHOLD_RULES, public_task as household_task
    if task in HOUSEHOLD_RULES:return household_task(task,budget)
    from .dynamic_protocol import RULES, public_task as dynamic_task
    if task in RULES:
        return dynamic_task(task,budget,curling_mode=curling_mode,curling_score_version=curling_score_version)
    Episode(budget)  # Same bounded primitives and request counting as the foundation.
    result = {
        "protocol": VERSION,
        "task": task,
        "rules": TASK_RULES[task],
        "budget": budget,
        "rule_status": "development; physical thresholds and formal protocol not frozen",
        "interactions": "Each move, gripper, wait, observe, act, submit or invalid request costs one interaction. Initial and action-attached observations are free. Release and withdraw within the budget.",
        "termination": "Submit early or use the full budget. The controller holds its final targets for at least 3 s of observation without further actions. For dominoes, the evaluator then triggers the first tile and observes propagation.",
        "physics": "Actions and waits advance physics in 0.004 s steps. By default physics pauses between requests.",
        "observations": "Three unannotated RGB views, ideal joint encoders and public calibration are available. Object ground truth, contacts, hidden physical parameters and live scores are withheld.",
    }
    if task == "tower":
        from copy import deepcopy
        from .tower_zone import BUILD_ZONE
        result["build_zone"] = deepcopy(BUILD_ZONE)
    return result
