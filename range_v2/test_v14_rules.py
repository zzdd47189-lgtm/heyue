import unittest
import numpy as np
import v14_rules as v

class V14Tests(unittest.TestCase):
    def fixture(self):
        p=np.tile(np.r_[np.linspace(100.15,101.85,10),np.linspace(101.85,100.15,10)],3)
        return np.column_stack([p+.03,p-.03,p])

    def test_repeated_edge_crosses_pass(self):
        x=v.range_stability(self.fixture(),100.,102.)
        self.assertIsNotNone(x)
        self.assertGreaterEqual(x['traversals'],2)
        self.assertLessEqual(x['median_traverse_minutes'],15)

    def test_symmetry(self):
        a=self.fixture(); b=np.column_stack([202.-a[:,1],202.-a[:,0],202.-a[:,2]])
        x=v.range_stability(a,100.,102.); y=v.range_stability(b,100.,102.)
        self.assertIsNotNone(x); self.assertIsNotNone(y)
        self.assertEqual(x['traversals'],y['traversals'])
        self.assertAlmostEqual(x['rail_drift'],y['rail_drift'])

    def test_no_traversal_or_drifting_band_rejected(self):
        a=np.tile([101.1,100.9,101.],(60,1))
        self.assertIsNone(v.range_stability(a,100.,102.))
        a=self.fixture(); a[30:]+=0.6
        self.assertIsNone(v.range_stability(a,100.,102.))

    def test_wick_only_not_a_traversal(self):
        a=np.tile([102.,100.,101.],(60,1))
        self.assertIsNone(v.range_stability(a,100.,102.))

if __name__=='__main__': unittest.main()
