import unittest
import numpy as np
import pandas as pd
import v6_rules as v

class V6Tests(unittest.TestCase):
    def test_choose_even_small_edge(self):
        self.assertEqual(v.choose_side(50.01),1)
        self.assertEqual(v.choose_side(49.99),-1)
        self.assertEqual(v.choose_side(50.),0)
        p=v.direction_support(68.8)
        self.assertAlmostEqual(p['up_support'],.688)
        self.assertAlmostEqual(p['up_support']+p['down_support'],1.)

    def test_direction_not_affected_by_future_outcomes(self):
        def row(t,score,d,label):
            return dict(t=t,d=d,direction=score,symbol='A',momentum=65.,rr=2.,label=label,
                        outcomes={'reversal_only':dict(net=.001,exit_time=t+5000,reason='reversal_exit',breakout=False,post_exit_break=label)})
        rows=[row(10000,50.1,1,-1),row(20000,49.9,-1,1),row(30000,60.,-1,-1)]
        df,st=v.portfolio(rows,'reversal_only',True)
        self.assertEqual(list(df.d),[1,-1])
        for x in rows: x['label']=-x['label']
        df2,st2=v.portfolio(rows,'reversal_only',True)
        self.assertEqual(list(df2.d),[1,-1])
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

    def test_preentry_wick_cross_does_not_block_recovered_signal(self):
        n=80; i=n-1
        ts=np.arange(n,dtype=np.int64)*5000
        a=np.tile([100.1,100.2,100.05,100.1,1000.,500.],(n,1))
        f=np.zeros((n,7)); f[:,6]=.001
        a[5,2]=99.90
        a[10,2]=99.88
        a[i-1,:4]=[100.1,100.2,99.60,99.70]
        a[i,:4]=[99.70,100.06,99.70,100.05]
        c=dict(d=1,L=100.,U=102.,n=30,p=100.05)
        stop,reason=v.local_stop(a,f,ts,i,c,.02)
        self.assertEqual(reason,'pass')
        self.assertGreater(stop['stop'],99.60)
        self.assertLess(stop['stop'],c['p'])
        self.assertGreaterEqual(stop['rr'],v.v.MIN_RR)
        c['p']=99.65
        self.assertEqual(v.local_stop(a,f,ts,i,c,.02)[1],'risk')
