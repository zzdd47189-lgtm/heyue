import unittest
from unittest.mock import patch
import numpy as np
import v19_rules as old
import v20_rules as v

class V20Tests(unittest.TestCase):
    def test_configs(self):
        self.assertEqual(len(v.CONFIGS),8)
        self.assertEqual(v.CONFIGS[v.BASELINE]['seconds'],30)
        self.assertFalse(v.CONFIGS[v.BASELINE]['adaptive'])

    def test_dynamic_direction_symmetry_and_bounds(self):
        f=np.array([[.8,1.2,.5,1.,.6,.8,.0001],[-.8,-1.2,-.5,1.,-.6,-.8,.0001]])
        a,p=v.dynamic_alpha(f,0,1); b,q=v.dynamic_alpha(f,1,-1)
        self.assertAlmostEqual(a,b); self.assertAlmostEqual(p,q)
        self.assertLess(a,.65); self.assertGreater(p,0)
        c,r=v.dynamic_alpha(f,0,-1)
        self.assertGreater(c,.65); self.assertLess(r,0)
        self.assertTrue(.35<=a<=.95)
        f[1,:]=np.nan
        self.assertEqual(v.dynamic_alpha(f,1,1),(.75,0.))
        self.assertEqual(v.dynamic_alpha(f,0,1),(a,p))

    def test_gate_fixed_comparator_and_five_second(self):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(900,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.zeros((len(a),7)); a[600:606,:4]=[101.8,102.12,101.8,102.1]
        cfg=v.CONFIGS[v.BASELINE]
        with patch.object(v,'momentum',return_value=(55.,True)),patch.object(old,'momentum',return_value=(55.,True)):
            self.assertTrue(v.gate(a,f,ts,605,100.,102.,1,cfg))
            self.assertEqual(v.gate(a,f,ts,605,100.,102.,1,cfg),old.gate(a,f,ts,605,100.,102.,1,cfg))
            self.assertTrue(v.gate(a,f,ts,600,100.,102.,1,v.CONFIGS[0]))

    def test_trailing_causal(self):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(900,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.tile([.8,1.2,.5,1.,.6,.8,.0001],(900,1))
        x=v.SearchCampaign(101.,int(ts[180]),100.,102.,60,{},v.CONFIGS[7])
        x.winner=1; x.unlock_time=int(ts[180]); x.unlock_raw=102.
        x.stop=x.initial_stop=101.5; x.close(-1,102.,int(ts[180]))
        a[180:192,:4]=[102.,102.12,101.99,102.10]
        for k in range(180,191):
            self.assertIsNone(x.step(a,f,ts,k)); self.assertEqual(x.stop,101.5)
        self.assertIsNone(x.step(a,f,ts,191))
        alpha,_=v.dynamic_alpha(f,191,1)
        self.assertAlmostEqual(x.stop,101.99+alpha*.13)
        self.assertEqual(len(x.alphas),1)

if __name__=='__main__': unittest.main()
