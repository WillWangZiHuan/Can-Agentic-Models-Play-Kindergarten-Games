from types import SimpleNamespace

import numpy as np
import pytest

from agentbenchmark.geometry import quat
from agentbenchmark.paper_creases import PaperCreases


def material():
    hinge = dict(parent='a', body='b', frame_q=quat([0, 0, 1], np.pi / 2),
                 spring_Nm_per_rad=.0264, rest_deg=0.)
    return PaperCreases(SimpleNamespace(joints=[hinge], parameters={
        'crease_yield_angle_deg': 15., 'crease_target_resolution_deg': .015}))


def orientations(degrees):
    # The bodies share a world rotation about z. The hinge itself bends about local y.
    q = np.asarray(quat([0, 0, 1], 1.21))
    r = np.asarray(quat([0, 1, 0], np.deg2rad(degrees)))
    product = [q[0]*r[0]-q[1:]@r[1:], *(q[0]*r[1:]+r[0]*q[1:]+np.cross(q[1:], r[1:]))]
    return [q, product]


def test_crease_load_unload_and_reverse_with_positive_work():
    model = material()
    for angle, rest in [(0, 0), (10, 0), (40, 25), (55, 40), (50, 40), (25, 40), (-5, 10)]:
        model.advance(orientations(angle))
        assert model.rest[0] == pytest.approx(rest)
    assert model.plastic_work_j == pytest.approx(.0264*np.deg2rad(15)*np.deg2rad(70))


def test_quaternion_sign_and_small_solver_jitter_do_not_change_fold():
    model = material()
    pose = np.array(orientations(35))
    model.advance(pose)
    work = model.plastic_work_j
    for p in [pose*[-1., -1., -1., -1.], [-pose[0], pose[1]], orientations(35.01)]:
        assert not model.advance(p).size
    assert model.plastic_work_j == work


def test_rigid_body_rotation_at_rest_never_opens_the_fold():
    model = material()
    for angle in np.linspace(-np.pi, np.pi, 32):
        q = quat([1, 2, -1], angle)
        assert not model.advance([q, q]).size
    assert model.rest.tolist() == [0.]
    assert model.plastic_work_j == 0.


def test_deep_fold_transfers_bending_once_and_preserves_distant_hinges(tmp_path):
    from pxr import Usd, UsdPhysics
    from agentbenchmark.household_assets import write_household_scene
    from agentbenchmark.household_scenes import build
    from agentbenchmark.paper_creases import MountedPaperCreases

    scene = build('grocery', 1001)
    path = tmp_path / 'grocery.usda'
    write_household_scene(scene, path)
    stage = Usd.Stage.Open(str(path))
    folds = MountedPaperCreases(scene, stage, '/World')
    hinges = scene.joints
    facets = set(scene.parameters['paper_facets'])

    def prim(name):
        return stage.GetPrimAtPath('/World/' + name)

    def strengths(joint):
        drive = UsdPhysics.DriveAPI.Get(prim(joint['name']), 'angular')
        return (drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get())

    def enabled(name):
        return UsdPhysics.Joint(prim(name)).GetJointEnabledAttr().Get()

    original = [strengths(h) for h in hinges]
    assert len(hinges) == 48 and len(facets) == 32
    assert not folds.damaged and not folds.discrete_hinges
    positions, orientations = (a.copy() for a in folds.layer_poses)
    target = next(i for i,h in enumerate(hinges) if h['parent'] != 'bag')
    orientations[folds.material.children[target]] = quat(folds.material.axes[target], np.deg2rad(110))
    folds.advance(orientations, positions)

    yielded = {i for i,h in enumerate(hinges) if enabled(h['name'] + '_yielded')}
    assert target in yielded and len(yielded) < len(hinges)
    active_faces = {n for i in yielded for n in (hinges[i]['body'], hinges[i]['parent']) if n in facets}
    enabled_faces = {n for n in facets if UsdPhysics.CollisionAPI(prim(n+'/sheet_collider')).GetCollisionEnabledAttr().Get()}
    assert enabled_faces == active_faces
    neighbors = {i for i,h in enumerate(hinges) if {h['body'],h['parent']} & active_faces} - yielded
    distant = set(range(len(hinges))) - yielded - neighbors
    assert neighbors and distant
    assert folds.discrete_hinges == yielded | neighbors
    for i,h in enumerate(hinges):
        assert enabled(h['name']) == (i not in yielded)
        for end in range(2):
            assert enabled(h['name'] + f'_edge_{end}_guard') == (i in yielded)
        if i in neighbors:
            assert strengths(h) == (0., 0.)
        if i in distant:
            assert strengths(h) == original[i]
    assert not folds.advance(orientations, positions).size
    assert folds.discrete_hinges == yielded | neighbors
