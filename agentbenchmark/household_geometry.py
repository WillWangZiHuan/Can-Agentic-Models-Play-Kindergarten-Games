"""Dimensions shared by the physical handles and their woven display mesh."""
import numpy as np
import math


def bag_handle_centers(side,count=85):
    angle=np.linspace(np.pi,0,count)
    return np.column_stack([.055*np.cos(angle),
        side*(.092+.006*np.sin(angle)+.0015*np.sin(3*angle)),
        .133+.061*np.maximum(np.sin(angle),0)**.46])


def eggs_lid_height(x,y):
    fade=np.clip(min((.0515-abs(x))/.008,(.0325-abs(y))/.008),0,1)
    relief=sum(math.exp(-((x-cx)/.013)**4-((y-cy)/.012)**4) for cx in [-.032,0,.032] for cy in [-.015,.015])
    return .019+.002*relief*fade
