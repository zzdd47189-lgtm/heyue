import unittest
from unittest.mock import patch
import numpy as np
import v4_adaptive as v

class AdaptiveTests(unittest.TestCase):
    def test_stop_never_retreats(self):
        self.assertEqual(v.next_stop(101,100,1),101)
        self.assertEqual(v.next_stop(101,102,1),102)
        self.assertEqual(v.next_stop(99,100,-1),99)
        self.assertEqual(v.next_stop(99,98,-1),98)

    def test_slow_bounce_exits_at_center(self):
        ts=np.arange(40)*5000
        p=np.linspace(100.1,101.9,40)
        a=np.column_stack([p,p+.015,p-.015,p])
        f=np.zeros((40,7))
        c=dict(i=0,d=1,L=100.,U=102.)
        with patch.object(v,'momentum',return_value=(45,False)):
            actual=v.adaptive(a,f,ts,c,.15,horizon=3)
        e=a[1,0]*(1+v.s.SLIP)
        k=next(k for k in range(1,37) if a[k,1]>=101.)
        x=max(101.,a[k,0])*(1-v.s.SLIP)
        expected=(x-e)/e-v.s.FEE*(1+x/e)
        self.assertAlmostEqual(actual[0],expected)

    def test_strong_bounce_trails_completed_minute(self):
        ts=np.arange(40)*5000
        p=np.linspace(100.1,101.9,40)
        p[24:]=100.8
        a=np.column_stack([p,p+.015,p-.015,p])
        f=np.zeros((40,7))
        c=dict(i=0,d=1,L=100.,U=102.)
        with patch.object(v,'momentum',return_value=(75,True)):
            actual=v.adaptive(a,f,ts,c,.15,horizon=3)
        e=a[1,0]*(1+v.s.SLIP)
        mid=(a[12:24,1].max()+a[12:24,2].min())/2
        self.assertLess(p[24],mid)
        x=p[24]*(1-v.s.SLIP)
        self.assertAlmostEqual(actual[0],(x-e)/e-v.s.FEE*(1+x/e))
        self.assertEqual(actual[1],0)
