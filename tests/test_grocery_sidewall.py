"""A scored lift must retain the entire item inside the live gussets."""
import numpy as np
import pytest

from agentbenchmark.evaluation import Trace, evaluate
from agentbenchmark.geometry import quat
from agentbenchmark.household_evaluation import audit, contained
from agentbenchmark.household_scenes import build
from test_household import open_bag_poses, frame, rim_grip, row


@pytest.mark.parametrize(('side_x','expected'), [(None,1), (.036,0), (.059,0)])
def test_item_leaves_gusset_during_lift(side_x,expected):
    scene=build('grocery')
    p=scene.parameters
    base=np.array(scene.mapping()['bag'].position)
    trace=Trace([],2.,.1,'synthetic_fixture')
    spread=open_bag_poses(scene)
    rows=[]
    for tick in range(51):
        f=frame(scene,tick*.1)
        pairs=[]
        if 1<=tick<=6:
            f.poses.update({n:q.copy() for n,q in spread.items()})
            pairs.append(('robot:/robot1/link7',p['rim_nodes'][0][0]))
        if tick>=2:
            xyz=[0.,.001,{2:.25,3:.20,4:.17,5:.13}.get(tick,.05)]
            if tick==20 and side_x is not None:
                xyz=[side_x,.001,.138]
            f.poses['pasta']=[*(base+xyz),*quat((0,0,1),np.pi/2)]
        events=[]
        if tick>=15:
            for n in ('bag','pasta',*p['paper_facets']):
                f.poses[n][2]+=.081
            pairs,events=rim_grip(scene,f)
            assert contained(scene,f,'pasta','bag',p['bag_inner_xy_m'],p['bag_floor_m'],p['bag_rim_m'])
        trace.frames.append(f)
        rows.append(row(tick,pairs,events))
    report=audit(scene,trace,rows)
    assert report['entered_through_open_mouth']==['pasta']
    assert report['final_lift_seconds']>=p['lift_hold_s']
    assert evaluate(scene,trace,report)['score']==expected
