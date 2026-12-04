"""Central construction boundary, including connected outside-support counterexamples."""
import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from agentbenchmark.scenes import build
from agentbenchmark.geometry import corners
from agentbenchmark.evaluation import evaluate
from agentbenchmark.export import write_scene, read_scene
from agentbenchmark.protocol import public_task
from test_evaluation import trace


def test_supply_is_outside_public_zone_and_noop_scores_zero():
    scene = build('tower')
    bounds = scene.parameters['build_zone']['xy_bounds_m']
    assert public_task('tower', 20)['build_zone'] == scene.parameters['build_zone']
    lo, hi = np.asarray(bounds)
    for body in scene.bodies:
        if body.role == 'material':
            p = corners(body)[:, :2]
            assert np.any(p.max(0) < lo) or np.any(p.min(0) > hi)
    assert evaluate(scene, trace(scene))['score'] == 0


@pytest.mark.parametrize('x,expected', [(0., .07), (.1325, .07), (.133, 0.), (.35, 0.)])
def test_entire_stable_stack_must_fit_inside_boundary(x, expected):
    scene = build('tower')
    def edit(f):
        f.poses['block_0'][:3] = [x, -.20, 0.]
        f.poses['block_1'][:3] = [x, -.20, .035]
    result = evaluate(scene, trace(scene, edit=edit))
    assert result['score'] == pytest.approx(expected)


def test_outside_member_invalidates_whole_connected_structure():
    scene = build('tower')
    def edit(f):
        f.poses['block_0'][:3] = [.1325, -.20, 0.]
        f.poses['block_1'][:3] = [.16, -.20, .035]
    result = evaluate(scene, trace(scene, edit=edit))
    assert result['score'] == 0
    group = next(c for c in result['details']['components'] if 'block_0' in c['objects'])
    assert 'block_1' in group['objects'] and 'outside_build_zone' in group['reasons']


def test_taller_outside_tower_does_not_hide_valid_inside_structure():
    scene = build('tower')
    def edit(f):
        f.poses['block_0'][:3] = [0., -.20, 0.]
        f.poses['block_1'][:3] = [.35, -.20, 0.]
        f.poses['block_2'][:3] = [.35, -.20, .035]
    assert evaluate(scene, trace(scene, edit=edit))['score'] == pytest.approx(.035)


def test_brief_final_window_crossing_rejected_even_with_small_stable_motion():
    scene = build('tower')
    def edit(f):
        f.poses['block_0'][:3] = [.133 if f.t == 4.5 else .1325, -.20, 0.]
    result = evaluate(scene, trace(scene, edit=edit))
    group = next(c for c in result['details']['components'] if 'block_0' in c['objects'])
    assert 'unstable' not in group['reasons']
    assert 'outside_build_zone' in group['reasons'] and result['score'] == 0


def test_zone_export_is_paint_not_physical_support(tmp_path):
    scene = build('tower')
    path = tmp_path / 'tower.usda'
    write_scene(scene, path)
    stage = Usd.Stage.Open(str(path))
    root = stage.GetPrimAtPath('/World/build_zone')
    meshes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)]
    assert len(meshes) == 4
    assert all(not p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.RigidBodyAPI) for p in meshes)
    assert read_scene(path.with_suffix('.json')).parameters['build_zone'] == scene.parameters['build_zone']


def test_only_table_supported_blocks_contribute_to_height():
    from agentbenchmark.contacts import audit_contacts
    scene = build('tower')
    def pose(frame):
        frame.poses['block_0'][:3] = [0., -.20, 0.]
        frame.poses['block_1'][:3] = [0., -.20, .0355]
    sample = trace(scene, edit=pose)
    table = 'fixture:/World/envs/env_0/Table'
    rows = [{'tick': i, 'monitor_ready': True, 'pairs': [[table, 'block_0']]}
            for i in range(len(sample.frames))]
    def rescore():
        contacts = audit_contacts(scene, rows, len(rows), round(sample.decision_end/sample.dt), dt=sample.dt)
        return evaluate(scene, sample, contacts)['score']
    assert evaluate(scene, sample)['score'] == pytest.approx(.0705)
    assert rescore() == pytest.approx(.035)
    for row in rows:
        row['pairs'] = []
    assert rescore() == 0.
    for row in rows:
        row['pairs'] = [[table, 'block_0'], ['block_0','block_1']]
    assert rescore() == pytest.approx(.0705)
