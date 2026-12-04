"""Combined launcher registry. The existing six-scene builders stay unchanged."""
from .scenes import NAMES as ORIGINAL_NAMES,build as original_build
from .dynamic_scenes import NAMES as DYNAMIC_NAMES,build as dynamic_build
from .household_scenes import NAMES as HOUSEHOLD_NAMES,build as household_build
from .challenge_scenes import NAMES as CHALLENGE_NAMES, build as challenge_build
NAMES={**ORIGINAL_NAMES,**DYNAMIC_NAMES,**HOUSEHOLD_NAMES,**CHALLENGE_NAMES}


def build(task,seed=0):
    if type(seed) is not int or seed<0:raise ValueError('Seed must be a nonnegative integer')
    if task in CHALLENGE_NAMES:return challenge_build(task,seed)
    if task in HOUSEHOLD_NAMES:return household_build(task,seed)
    return dynamic_build(task,seed) if task in DYNAMIC_NAMES else original_build(task,seed)
