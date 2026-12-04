"""Numerical equivalence to the original scalar separating-axis calculation."""
import math
import numpy as np
import pytest
from agentbenchmark.geometry import box_gap, quat, rotation


def scalar_gap(a, b):
    ca, ra, ha = a; cb, rb, hb = b
    axes = [*ra.T, *rb.T, *[np.cross(x, y) for x in ra.T for y in rb.T]]
    axes = np.array([x/np.linalg.norm(x) for x in axes if np.linalg.norm(x) > 1e-10])
    return float(np.max(np.abs(axes@(cb-ca)) - np.abs(axes@ra)@ha - np.abs(axes@rb)@hb))


def test_random_rotated_boxes_match_scalar_separating_axes():
    rng = np.random.default_rng(20261112)
    for _ in range(1000):
        boxes = [(rng.uniform(-1, 1, 3), rotation(quat(rng.normal(size=3), rng.uniform(-math.pi, math.pi))),
                  rng.uniform(.001, .3, 3)) for _ in range(2)]
        assert box_gap(*boxes) == pytest.approx(scalar_gap(*boxes), abs=1e-12, rel=0)


@pytest.mark.parametrize('angle', [0., 1e-12, .999e-10, 1.001e-10, math.pi/2, math.pi])
@pytest.mark.parametrize('gap', [-.001, 0., .001-1e-8, .001, .001+1e-8])
def test_parallel_axes_and_contact_threshold_keep_same_decision(angle, gap):
    a = (np.zeros(3), np.eye(3), np.array([.05, .02, .01]))
    b = (np.array([.1+gap, 0., 0.]), rotation(quat((1, 0, 0), angle)), np.array([.05, .02, .01]))
    before, after = scalar_gap(a, b), box_gap(a, b)
    assert after == pytest.approx(before, abs=1e-12, rel=0)
    assert (after <= .001) == (before <= .001)
