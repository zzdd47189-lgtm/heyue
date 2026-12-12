import unittest
import numpy as np
import pandas as pd
import v6_rules as v

class V6Tests(unittest.TestCase):
    def test_choose_even_small_edge(self):
        p=v.probs({5:[10,50,11]},55.)
        self.assertEqual(v.choose_side(p,55.),1)
        self.assertAlmostEqual(p['p_up']+p['p_down']+p['p_none'],1.)
        self.assertEqual(v.choose_side(v.probs({5:[11,50,10]},55.),55.),-1)
    def test_calibration_does_not_see_holdout(self):
        rows=[dict(t=v.CUT1-3600000,symbol='A',direction=55.,label=1),
              dict(t=v.CUT1-1000,symbol='B',direction=55.,label=-1),
              dict(t=v.CUT1+1000,symbol='C',direction=55.,label=-1)]
        self.assertEqual(v.calibration(rows),{5:[0,0,1]})
    def test_breakout_two_closed_minutes_and_no_partial(self):
        idx=np.arange(31)*60000
        p=np.full(31,101.)
        p[0]=105.; p[2]=103.; p[4:6]=99.
        m=pd.DataFrame({'close':p},index=idx)
        self.assertEqual(v.breakout(m,1,100.,102.),-1)
        self.assertIsNone(v.breakout(m.iloc[:-1],1,100.,102.))
    def test_long_stable_range(self):
        c=101+0.9*np.sin(np.arange(60)*np.pi/3)
        o=np.column_stack([c+.15,c-.15,c])
        b=v.ranges(o)
        self.assertIsNotNone(b)
        self.assertIn(b[-1],(30,45,60))
    def test_reversal_exit_without_midpoint_target(self):
        j=5; n=j+v.H+1
        a=np.tile([100.,100.05,99.95,100.,1000.,500.],(n,1))
        f=np.zeros((n,7)); ts=np.arange(n,dtype=np.int64)*5000
        f[:,6]=.001
        a[5:10,:4]=[100.3,100.6,100.25,100.5]
        a[5,0]=100.
        a[10:13,:4]=[100.4,100.45,100.3,100.35]
        f[10:12,:3]=[-.2,-.2,-.2]
        c=dict(i=4,d=1,L=100.,U=102.,stop=99.8)
        result=v.simulate(a,f,ts,c,False)
        self.assertEqual(result['reason'],'reversal_exit')
        self.assertEqual(result['exit_time'],60000)
