"""Evaluator-only pilot layouts. Never send positions or layout IDs to policy."""
from robotower.materials import inventory as original_inventory
from robotower.protocol import LAYOUT_IDS


def inventory(layout_id=0):
    if type(layout_id) is not int or layout_id not in LAYOUT_IDS:
        raise ValueError('Unknown pilot layout')
    parts = original_inventory()
    if layout_id == 1:
        return [(name, kind, (-x, y)) for name, kind, (x, y) in parts]
    if layout_id == 2:
        return [(name, kind, (x, y + .16)) for name, kind, (x, y) in parts]
    return parts
