import copy
import unittest
import numpy as np
from robotower.scoring import score,adjacent
from robotower.materials import inventory,describe


def obj(x=0,z=0,kind='block',q=(1,0,0,0)):
    return dict(**describe(kind),position=[x,0,z],orientation_wxyz=q)


def evaluate(objects,robot=None):
    frames=[copy.deepcopy(objects) for _ in range(31)]
    robot=robot or [[[2,2,2],[3,3,3]]]
    return score(frames,[robot]*31,0,.1)


class ScoreTest(unittest.TestCase):
    def test_stack_and_floating_material(self):
        r=evaluate({'a':obj(),'b':obj(z=.035),'stock':obj(x=1,z=.5)})
        self.assertAlmostEqual(r['height_m'],.07)
    def test_floating(self):
        self.assertEqual(evaluate({'a':obj(z=.2)})['height_m'],0)
    def test_robot_holding_and_side_bracing(self):
        for box in [[[0,0,.04],[.01,.01,.08]],[[.018,-.01,0],[.02,.01,.04]]]:
            self.assertEqual(evaluate({'a':obj()},[box])['height_m'],0)
    def test_structure_crossing_old_border_is_eligible(self):
        r=evaluate({'a':obj(x=.19),'b':obj(x=.155,z=.035)})
        self.assertAlmostEqual(r['height_m'],.07)
        self.assertTrue(all(c['eligible'] for c in r['components']))
    def test_structure_away_from_old_build_area_is_eligible(self):
        self.assertAlmostEqual(evaluate({'a':obj(x=.5),'b':obj(x=.5,z=.035)})['height_m'],.07)
    def test_rotation_detects_moving_tip(self):
        frames=[{'a':obj(kind='bar')} for _ in range(31)]
        frames[-1]['a']['orientation_wxyz']=[np.cos(.05),0,0,np.sin(.05)]
        r=score(frames,[[[[2,2,2],[3,3,3]]]]*31,0,.1)
        self.assertIn('unstable',r['components'][0]['reasons'])
    def test_initial_materials_use_the_same_scoring_rule(self):
        objects={name:{**describe(kind),'position':[*xy,0],'orientation_wxyz':[1,0,0,0]}
                 for name,kind,xy in inventory()}
        self.assertAlmostEqual(evaluate(objects)['height_m'],.035)
    def test_missing_clearance_fails_closed(self):
        with self.assertRaises(ValueError):score([{'a':obj()}]*31,[[]]*31,0,.1)

if __name__=='__main__':unittest.main()
