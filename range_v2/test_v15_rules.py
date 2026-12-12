import unittest
from unittest.mock import patch
import numpy as np
import v15_rules as v

class V15Tests(unittest.TestCase):
    def fixture(self):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(1200,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.zeros((len(a),7))
        return a,f,ts

    def breakout_fixture(self):
        a,f,ts=self.fixture()
        a[204:216,:4]=[102.15,102.18,102.13,102.15]
        a[216:228,:4]=[102.35,102.38,102.33,102.35]
        a[216:228,4]=2000.
        a[228:240,:4]=[102.35,102.80,102.30,102.75]
        a[240:,:4]=[102.40,102.45,102.35,102.40]
        return a,f,ts

    def test_range_remains_locked(self):
        a,f,ts=self.fixture()
        with patch.object(v,'momentum',return_value=(90.,True)):
            x=v.simulate_center(a,f,ts,179,100.,102.)
        self.assertFalse(x['unlocked'])
        self.assertEqual(x['reason'],'locked_timeout')
        self.assertAlmostEqual(x['net'],-.0028,places=6)

    def test_weak_breakout_does_not_unlock(self):
        a,f,ts=self.breakout_fixture()
        with patch.object(v,'momentum',return_value=(45.,True)):
            self.assertFalse(v.momentum_break(a,f,ts,227,100.,102.,1))
            x=v.simulate_center(a,f,ts,179,100.,102.)
        self.assertFalse(x['unlocked'])

    def test_strong_breakout_midpoint_trail(self):
        a,f,ts=self.breakout_fixture()
        with patch.object(v,'momentum',return_value=(80.,True)):
            self.assertTrue(v.momentum_break(a,f,ts,227,100.,102.,1))
            x=v.simulate_center(a,f,ts,179,100.,102.)
        self.assertEqual(x['unlock_side'],1)
        self.assertEqual(x['unlock_time'],int(ts[228]))
        self.assertEqual(x['reason'],'gap_midpoint_trail')
        self.assertAlmostEqual(x['final_stop'],102.55)
        self.assertEqual(x['exit_time'],int(ts[240]))

    def test_insufficient_volume(self):
        a,f,ts=self.breakout_fixture()
        a[:,4]=1000.
        with patch.object(v,'momentum',return_value=(90.,True)):
            self.assertFalse(v.momentum_break(a,f,ts,227,100.,102.,1))

    def test_mirrored_short(self):
        a,f,ts=self.breakout_fixture()
        a[:,:4]=np.column_stack([202.-a[:,0],202.-a[:,2],202.-a[:,1],202.-a[:,3]])
        with patch.object(v,'momentum',return_value=(80.,True)):
            x=v.simulate_center(a,f,ts,179,100.,102.)
        self.assertEqual(x['unlock_side'],-1)
        self.assertEqual(x['reason'],'gap_midpoint_trail')
        self.assertAlmostEqual(x['final_stop'],99.45)

if __name__=='__main__': unittest.main()
