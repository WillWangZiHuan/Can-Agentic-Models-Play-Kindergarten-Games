"""Measured-state fixtures for setup rejection; not physics stability evidence."""
import math
from copy import deepcopy
import pytest

from agentbenchmark.geometry import quat
from agentbenchmark.initialization import screen, settling_seconds
from agentbenchmark.scenes import build
from test_evaluation import trace


def test_fixed_fixture_quaternion_sign_is_not_motion():
    from agentbenchmark.dynamic_scenes import build as dynamic_scene
    from agentbenchmark.evaluation import validate_frame
    scene=dynamic_scene('train')
    recording=trace(scene,seconds=0,decision=0)
    frame=recording.frames[0]
    for body in scene.bodies:
        if body.static:frame.poses[body.name][3:]=[-x for x in body.q]
    validate_frame(scene,frame)
    recording.validate(scene)
    frame.poses['tie_55'][3:]=quat((0,0,1),.01)
    with pytest.raises(ValueError,match='Fixed fixture moved'):
        validate_frame(scene,frame)
    with pytest.raises(ValueError,match='Fixed fixture moved'):
        recording.validate(scene)


@pytest.mark.parametrize("task", ["tower", "jenga", "cantilever", "rods", "rocker", "domino"])
def test_nominal_setup_and_early_settling_are_allowed(task):
    scene = build(task)
    body = next(b for b in scene.bodies if not b.static)
    def edit(frame):
        if frame.t < 1:
            frame.poses[body.name][2] += .01 * (1 - frame.t)
    report = screen(scene, trace(scene, seconds=settling_seconds(scene), edit=edit).frames, .1)
    assert report["passed"], report
    assert report["native_task_accepted"] is False


@pytest.mark.parametrize("damage", ["still_moving", "below_table", "jenga_shift", "jenga_rotation",
                                    "good_domino_fallen", "fallen_domino_changed", "ball_lost", "rod_lost"])
def test_damaged_setup_never_enters_decision_phase(damage):
    task = {"jenga_shift": "jenga", "jenga_rotation": "jenga", "good_domino_fallen": "domino",
            "fallen_domino_changed": "domino", "ball_lost": "rods", "rod_lost": "rods"}.get(damage, "tower")
    scene = build(task)
    name = next(b.name for b in scene.bodies if not b.static)
    def edit(frame):
        if damage == "still_moving": frame.poses[name][0] += .01 * frame.t
        if damage == "below_table": frame.poses[name][2] = -.1
        if damage == "jenga_shift": frame.poses[name][0] += .02
        if damage == "jenga_rotation": frame.poses[name][3:] = quat((0, 0, 1), math.pi / 4)
        if damage == "good_domino_fallen":
            good = next(n for n in scene.parameters["order"] if n not in scene.parameters["initially_fallen"])
            frame.poses[good][3:] = quat((0, 1, 0), math.pi / 2)
        if damage == "fallen_domino_changed":
            frame.poses[scene.parameters["initially_fallen"][0]][3:] = [1, 0, 0, 0]
        if damage == "ball_lost": frame.poses["ball_00"][2] = .03
        if damage == "rod_lost": frame.poses["rod_00"][0] = 2.
    assert not screen(scene, trace(scene, seconds=settling_seconds(scene), edit=edit).frames, .1)["passed"]


def test_short_or_missing_initialization_frames_are_not_accepted():
    scene = build("tower")
    frames = trace(scene, seconds=3).frames
    with pytest.raises(ValueError, match="requires 3 seconds"):
        screen(scene, frames[:-1], .1)
    del frames[10]
    with pytest.raises(ValueError, match="discontinuous"):
        screen(scene, frames, .1)


@pytest.mark.parametrize(('task', 'item', 'position', 'rule'), [
    ('tower', 'block_0', (0., -.20, .002), 'empty_build_zone'),
    ('cantilever', 'wood_00', (-.13, -.16, .035), 'stock_starts_on_table'),
    ('rocker', 'cargo_0', (0., -.06, .2155), 'stock_starts_on_table'),
    ('domino', 'domino_04', (.49, -.45, .0065), 'fallen_domino_at_initial_break'),
])
def test_stable_but_misplaced_stock_fails_reset(task, item, position, rule):
    scene = build(task)
    def edit(frame):
        frame.poses[item][:3] = position
    frames = trace(scene, seconds=3., edit=edit).frames
    assert {'check': rule, 'body': item} in screen(scene, frames, .1)['failures']


def test_rods_require_fixed_longer_settling_even_if_fixture_is_motionless():
    scene = build("rods")
    assert settling_seconds(scene) == 60.
    # Archived v6 runs used the same geometry and a 20 s acquisition.
    assert screen(scene, trace(scene, seconds=20).frames, .1)["passed"]
    scene.parameters["layout_version"] = "legacy"
    assert settling_seconds(scene) == 20.
    with pytest.raises(ValueError, match="requires 20 seconds"):
        screen(scene, trace(scene, seconds=3).frames, .1)


@pytest.mark.parametrize("damage", [None, "good_fallen", "fallen_upright"])
def test_domino_initialization_respects_box_axis_symmetry(damage):
    scene = build("domino")
    def edit(frame):
        if damage == "good_fallen":
            frame.poses["domino_01"][3:] = quat((0, 1, 0), math.pi / 2)
        if damage == "fallen_upright":
            frame.poses[scene.parameters["initially_fallen"][0]][3:] = [1, 0, 0, 0]
    frames = trace(scene, seconds=3, edit=edit).frames
    flipped = deepcopy(frames)
    for frame in flipped:
        for name in scene.parameters["order"]:
            w, x, y, z = frame.poses[name][3:]
            frame.poses[name][3:] = [-x, w, z, -y]
    original = screen(scene, frames, .1)
    assert original["passed"] is (damage is None)
    assert screen(scene, flipped, .1) == original
