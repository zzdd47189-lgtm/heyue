import unittest
from unittest.mock import patch
import numpy as np
import v13_rules as v

class V13Tests(unittest.TestCase):
    def fixture(self):
        a=np.tile([100.05,100.08,100.02,100.05,1000.,500.],(1500,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.zeros((len(a),7))
        return a,f,ts

    def test_unpaired_stop(self):
        a,f,ts=self.fixture()
        a[181:,:4]=[99.,99.05,98.95,99.]
        with patch.object(v,'edge',return_value=False):
            x=v.simulate_pair(a,f,ts,179,100.,102.,1)
        self.assertEqual(x['reason'],'single_gap_stop')
        self.assertFalse(x['paired'])
        self.assertLess(x['net'],0)

    def test_pair_equal_quantity_locked_timeout(self):
        a,f,ts=self.fixture()
        a[200:202,:4]=[101.95,101.98,101.92,101.95]
        a[202:,:4]=[101.,101.05,100.95,101.]
        with patch.object(v,'edge',side_effect=lambda a,f,k,L,U,d:k==200 and d==-1):
            x=v.simulate_pair(a,f,ts,179,100.,102.,1)
        self.assertEqual(x['reason'],'locked_timeout')
        self.assertTrue(x['paired'])
        self.assertFalse(x['unlocked'])
        self.assertGreater(x['net'],0)
        self.assertAlmostEqual(x['net'],sum(z['net'] for z in x['legs'].values()))

    def test_unlock_on_up_breakout_without_score(self):
        a,f,ts=self.fixture()
        a[200:202,:4]=[101.95,101.98,101.92,101.95]
        a[202:204,:4]=[102.,102.03,101.97,102.]
        a[204:,:4]=[102.2,102.23,102.17,102.2]
        with patch.object(v,'edge',side_effect=lambda a,f,k,L,U,d:k==200 and d==-1):
            x=v.simulate_pair(a,f,ts,179,100.,102.,1)
        self.assertTrue(x['unlocked'])
        self.assertEqual(x['unlock_side'],1)
        self.assertEqual(x['unlock_time'],int(ts[228]))
        self.assertEqual(x['legs']['-1']['exit_time'],x['unlock_time'])
        self.assertGreater(x['legs']['1']['exit_time'],x['unlock_time'])

if __name__=='__main__': unittest.main()
