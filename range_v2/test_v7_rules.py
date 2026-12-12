import unittest
import numpy as np
import v7_rules as v

class V7Tests(unittest.TestCase):
    def test_confirm_requires_reclaim_and_break(self):
        a=np.tile([100.,100.03,99.97,100.,1000.,500.],(30,1))
        a[25,:4]=[99.98,100.02,99.90,99.95]
        a[26,:4]=[99.95,100.02,99.94,100.00]
        a[27,:4]=[100.,100.10,99.99,100.09]
        self.assertTrue(v.confirm_structure(a,27,100.,102.,1))
        self.assertFalse(v.confirm_structure(a,26,100.,102.,1))
        self.assertFalse(v.confirm_structure(a,27,100.,102.,-1))

    def test_decay_and_future_invariance(self):
        n=100; ts=np.arange(n,dtype=np.int64)*5000
        a=np.tile([100.5,100.52,100.48,100.5,1000.,500.],(n,1))
        for k,height in [(4,.60),(30,.42),(56,.12)]:
            a[k:k+13,:4]=[100+height,100+height+.01,100+height-.01,100+height]
            a[k,:4]=[100.,100.02,99.98,100.]
        x,num=v.edge_strength(a,ts,75,100.,102.,30,1)
        self.assertEqual(num,3)
        self.assertLess(x,0.)
        a[76:,:4]=[101.9,102.,101.8,101.9]
        self.assertEqual((x,num),v.edge_strength(a,ts,75,100.,102.,30,1))

    def test_direction_no_future_and_bounded(self):
        a=np.tile([100.,100.02,99.98,100.,1000.,500.],(100,1))
        ts=np.arange(100,dtype=np.int64)*5000
        f=np.zeros((100,7))
        a[40:51,3]=np.linspace(100.,100.3,11)
        a[40:51,5]=800.
        f[50,0]=.4
        x=v.current_direction(a,f,ts,50,100.,102.,30,{'direction':50.})
        self.assertGreater(x['direction'],50.)
        self.assertLessEqual(x['direction'],100.)
        a[51:,:]=1000.
        f[51:,:]=1000.
        self.assertEqual(x,v.current_direction(a,f,ts,50,100.,102.,30,{'direction':50.}))

if __name__=='__main__': unittest.main()
