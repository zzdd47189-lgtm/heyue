import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import v18_rules as old
import v19_rules as v

class V19Tests(unittest.TestCase):
    def test_grid_baseline(self):
        self.assertEqual(len(v.CONFIGS),48)
        self.assertEqual(len({tuple(c.values()) for c in v.CONFIGS}),48)
        c=v.CONFIGS[v.BASELINE]
        self.assertEqual((c['seconds'],c['score'],c['distance'],c['buffer'],c['alpha']),(60,55,.03,1.,.25))

    def test_gate_baseline_matches(self):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(900,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.zeros((len(a),7))
        a[600:612,:4]=[101.8,102.12,101.8,102.1]
        c=v.CONFIGS[v.BASELINE]
        with patch.object(v,'momentum',return_value=(55.,True)),patch.object(old,'momentum',return_value=(55.,True)):
            self.assertTrue(old.momentum_break(a,f,ts,611,100.,102.,1))
            self.assertEqual(v.gate(a,f,ts,611,100.,102.,1,c),old.momentum_break(a,f,ts,611,100.,102.,1))
        c=dict(c,seconds=30)
        a[600:606,:4]=[101.8,102.12,101.8,102.1]
        with patch.object(v,'momentum',return_value=(55.,True)):
            self.assertTrue(v.gate(a,f,ts,605,100.,102.,1,c))
        self.assertFalse(v.gate(a,f,ts,606,100.,102.,1,c))

    def test_scaled_stop_baseline(self):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(900,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        orig=old.reversal_stop(a,ts,611,101.2,100.9,2.,1)
        self.assertIsNotNone(orig)
        self.assertAlmostEqual(v.scaled_stop(a,ts,611,101.2,100.9,2.,1,1.),orig)
        self.assertGreater(v.scaled_stop(a,ts,611,101.2,100.9,2.,1,.75),orig)

    def test_skipped_events_preserve_baseline(self):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(900,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.zeros((len(a),7))
        # Candidate at minute close, entry next open, momentum breakout later.
        a[600:612,:4]=[101.8,102.12,101.8,102.1]
        a[612:624,:4]=[102.1,102.25,102.08,102.2]
        a[624:,:4]=[102.09,102.11,102.07,102.09]
        c=v.CONFIGS[v.BASELINE]
        p=(a,f,ts,pd.DataFrame(),pd.DataFrame(),{179:(100.,102.,60,{})},np.array([179]),[0,len(a)],set())
        with patch.object(v,'momentum',return_value=(80.,True)),patch.object(old,'momentum',return_value=(80.,True)),patch.object(v,'confirmed_pivot',return_value=101.8),patch.object(old,'confirmed_pivot',return_value=101.8):
            rows,state=v.process_config(p,(None,None),'TEST',c)
            x=old.Campaign(float(a[180,0]),int(ts[180]),100.,102.,60,{})
            expected=None
            for k in range(180,len(a)):
                expected=x.step(a,f,ts,k)
                if expected is not None: break
        self.assertIsNotNone(expected)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['reason'],expected['reason'])
        self.assertAlmostEqual(rows[0]['net'],expected['net'])
        self.assertEqual(rows[0]['unlock_time'],expected['unlock_time'])

if __name__=='__main__': unittest.main()
