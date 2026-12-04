from collections import Counter
import numpy as np
from robotower import materials


def test_current_inventory_without_step():
    parts = materials.inventory()
    assert Counter(kind for _, kind, _ in parts) == {
        'block': 4, 'bar': 2, 'plate': 2, 'ell': 2, 'tee': 1,
    }
    expected_positions = {
        **{f'block_{i}': (-.34 + .08*i, -.29) for i in range(4)},
        'ell_0': (-.04, -.14), 'ell_1': (.12, -.27),
        'tee_0': (-.44, -.29), 'bar_0': (-.42, -.40),
        'bar_1': (-.24, -.40), 'plate_0': (.12, -.14),
        'plate_1': (.12, -.40),
    }
    assert {name: xy for name, _, xy in parts} == expected_positions
    assert len(parts) == len(expected_positions)
    for kind, size in {
        'block': (.035, .035, .035), 'bar': (.100, .025, .025),
        'plate': (.100, .060, .012), 'ell': (.100, .065, .025),
        'tee': (.100, .080, .025),
    }.items():
        np.testing.assert_allclose(materials.SIZES[kind], size, atol=1e-12)
