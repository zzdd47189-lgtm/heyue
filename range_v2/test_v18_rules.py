import unittest
from unittest.mock import patch
import numpy as np
import v18_rules as v

class V18Tests(unittest.TestCase):
    def fixture(self):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(900,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.zeros((len(a),7))
        return a,f,ts

    def test_latest_confirmed_pivot_no_future(self):
        a,f,ts=self.fixture()
        a[120:132,2]=100.6
        a[144:156,2]=100.7
        self.assertAlmostEqual(v.confirmed_pivot(a,ts,167,1),100.7)
        a[168:,2]=80.
        self.assertAlmostEqual(v.confirmed_pivot(a,ts,167,1),100.7)
        a[:,:4]=np.column_stack([202-a[:,0],202-a[:,2],202-a[:,1],202-a[:,3]])
        self.assertAlmostEqual(v.confirmed_pivot(a,ts,167,-1),101.3)

    def test_favorable_midpoint_no_cost_gate(self):
        a,f,ts=self.fixture()
        x=v.Campaign(101.,int(ts[180]),100.,102.,60,{})
        x.winner=1; x.unlock_time=int(ts[180]); x.unlock_raw=102.
        x.stop=x.initial_stop=101.5
        x.close(-1,102.,int(ts[180]))
        a[180:192,:4]=[102.,102.12,101.99,102.10]
        for k in range(180,192): self.assertIsNone(x.step(a,f,ts,k))
        self.assertAlmostEqual(x.stop,102.0225)
        # An unfavorable candle can hold above the stop but cannot raise it.
        a[192:204,:4]=[102.30,102.35,102.15,102.20]
        for k in range(192,204): self.assertIsNone(x.step(a,f,ts,k))
        self.assertAlmostEqual(x.stop,102.0225)
        a[204,:4]=[102.,102.03,101.99,102.02]
        z=x.step(a,f,ts,204)
        self.assertEqual(z['reason'],'gap_midpoint_trail')
        self.assertIsNotNone(z['retained_leg_net'])
        self.assertIsNotNone(z['post_unlock_gross'])

if __name__=='__main__': unittest.main()
