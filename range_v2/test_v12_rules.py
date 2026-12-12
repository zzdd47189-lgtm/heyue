import unittest
import numpy as np
import v12_rules as v
import v10_rules as old

class V12Tests(unittest.TestCase):
    def fixture(self):
        a=np.tile([100.,100.05,99.95,100.,1000.,500.],(800,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        return a,ts

    def test_pivot_buffer_and_cap(self):
        a,ts=self.fixture()
        for d,pivot in ((1,99.8),(-1,100.2)):
            stop=v.reversal_stop(a,ts,179,100.,pivot,2.,d)
            self.assertIsNotNone(stop)
            self.assertGreater(d*(pivot-stop),0)
            self.assertLessEqual(d*(100.-stop)/100.,v.s.MAXSTOP)
            self.assertIsNone(v.reversal_stop(a,ts,179,100.,100.-d*1.,2.,d))

    def test_future_data_cannot_move_stop(self):
        a,ts=self.fixture()
        x=v.reversal_stop(a,ts,179,100.,99.8,2.,1)
        a[180:,:4]=[80.,120.,60.,90.]
        self.assertEqual(x,v.reversal_stop(a,ts,179,100.,99.8,2.,1))

    def test_wait_entry_same_timing_and_pivot(self):
        a,ts=self.fixture()
        a[:180,:4]=[100.05,100.08,100.02,100.05]
        a[180:204,:4]=[99.7,99.75,99.65,99.7]
        a[204:216,:4]=[99.7,100.02,99.60,99.65]
        a[216:,:4]=[99.65,99.70,99.60,99.65]
        c=v.reverse_signal(dict(i=179,d=1,direction=65.,stop=99.8,L=100.,U=102.))
        x,why=old.wait_entry(a,ts,c)
        y,why2=v.wait_entry(a,ts,c)
        self.assertEqual((why,why2),('pass','pass'))
        self.assertEqual(x[:2],y[:2])
        self.assertGreater(y[2],100.02)
        self.assertAlmostEqual(y[2],v.reversal_stop(a,ts,215,y[1],100.02,2.,-1))

if __name__=='__main__': unittest.main()
