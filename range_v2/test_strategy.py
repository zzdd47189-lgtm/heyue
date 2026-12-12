import unittest
import numpy as np
import strategy as s

class Tests(unittest.TestCase):
    def test_aggregation(self):
        b=s.aggregate([1700000000000,1700000001000,1700000010000],[100,101,102],[1,2,1],[False,True,False]); self.assertEqual(len(b),3); self.assertEqual(b.iloc[0].buy,100); self.assertEqual(b.iloc[0].quote,302); self.assertEqual(b.iloc[1].quote,0)
    def test_stop_priority(self):
        a=np.tile([100.,100.,100.,100.,1000.,500.],(s.H+1,1)); a[1,1]=102.; a[1,2]=98.
        f=np.zeros((s.H+1,7)); c=dict(i=0,d=1,L=99.8,U=101.2,p=100.)
        r=s.simulate(a,f,c,.25); self.assertEqual(r[1],'hard_stop'); self.assertEqual(r[0][1],1); self.assertLess(r[0][0],0)
    def test_symmetry_and_weights(self):
        self.assertAlmostEqual(s.W.sum(),1); self.assertAlmostEqual(s.SW.sum(),1); self.assertEqual(s.W[0],.5); self.assertEqual(s.SW[0],.5)
        d1,st1,t1=s.levels(dict(d=1,L=99,U=101),99.2,.3); d2,st2,t2=s.levels(dict(d=-1,L=99,U=101),100.8,.3); self.assertAlmostEqual(d1,d2); self.assertAlmostEqual(st1+st2,200); self.assertAlmostEqual(t1+t2,200)
    def test_paper_pending(self):
        a=np.tile([100.,100.,100.,100.,1000.,500.],(2,1)); f=np.zeros((2,7)); c=dict(i=0,d=1,L=99.8,U=101.2,p=100.)
        self.assertEqual(s.simulate(a,f,c,.25,complete=False)['status'],'OPEN')
if __name__=='__main__': unittest.main()
