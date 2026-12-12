import unittest
import numpy as np
import v8_rules as v

class V8Tests(unittest.TestCase):
    def test_flip_and_preserve_signal(self):
        c=dict(d=1,direction=62.,stop=99.8,L=100.,U=102.,t=10000,label=-1)
        x=v.reverse_signal(c)
        self.assertEqual(x['d'],-1)
        self.assertEqual(x['direction'],38.)
        self.assertEqual(x['t'],c['t'])
        self.assertEqual(x['label'],-1)
        self.assertEqual(c['d'],1)
        entry,stop=v.reverse_entry(100.05,x)
        original=100.05*(1+v.s.SLIP)
        self.assertGreater(stop,entry)
        self.assertAlmostEqual((stop-entry)/entry,(original-c['stop'])/original)

    def test_reverse_short_signal_to_long(self):
        c=dict(d=-1,direction=42.,stop=102.2,L=100.,U=102.)
        x=v.reverse_signal(c)
        entry,stop=v.reverse_entry(101.95,x)
        self.assertEqual(x['d'],1)
        self.assertLess(stop,entry)
        self.assertEqual(v.choose_side(x['direction']),1)

    def test_reverse_stop_uses_actual_high_for_short(self):
        c=v.reverse_signal(dict(i=1,d=1,direction=65.,stop=99.8,L=100.,U=102.))
        n=2+v.H
        a=np.tile([100.05,100.08,100.02,100.05,1000.,500.],(n,1))
        a[2,1]=101.
        f=np.zeros((n,7))
        ts=np.arange(n,dtype=np.int64)*5000
        result=v.simulate(a,f,ts,c)
        self.assertEqual(result['reason'],'initial_stop')
        self.assertLess(result['net'],0.)
        self.assertGreater(result['initial_stop'],result['entry'])

    def test_original_gap_reject_preserved(self):
        x=v.reverse_signal(dict(d=1,direction=60.,stop=99.8,L=100.,U=102.))
        self.assertIsNone(v.reverse_entry(99.6,x))

if __name__=='__main__': unittest.main()
