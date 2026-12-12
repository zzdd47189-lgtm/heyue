import unittest
import numpy as np
import v10_rules as v

class V10Tests(unittest.TestCase):
    def fixture(self):
        i=11; n=i+1+v.WAIT+v.H+24
        a=np.tile([100.05,100.08,100.02,100.05,1000.,500.],(n,1))
        f=np.zeros((n,7))
        ts=np.arange(n,dtype=np.int64)*5000
        c=v.reverse_signal(dict(i=i,d=1,direction=65.,stop=99.8,L=100.,U=102.))
        return a,f,ts,c

    def test_wait_for_two_minute_closes_then_retest(self):
        a,f,ts,c=self.fixture()
        a[12:36,:4]=[99.7,99.75,99.65,99.7]
        a[36:48,:4]=[99.7,100.02,99.60,99.65]
        a[48:,:4]=[99.65,99.70,99.60,99.65]
        x,why=v.wait_entry(a,ts,c)
        self.assertEqual(why,'pass')
        self.assertEqual(x[0],48)
        self.assertGreater(x[2],100.02)
        self.assertLessEqual((x[2]-x[1])/x[1],v.s.MAXSTOP)
        y=v.simulate(a,f,ts,c)
        self.assertEqual(y['entry_time'],int(ts[48]))
        self.assertTrue(y['breakout'])
        self.assertEqual(y['reason'],'timeout')
        a[49:,:4]=[90.,90.1,89.9,90.]
        self.assertEqual((x,why),v.wait_entry(a,ts,c))

    def test_no_breakout_no_order(self):
        a,f,ts,c=self.fixture()
        self.assertEqual(v.wait_entry(a,ts,c)[1],'no_confirmed_breakout')

    def test_no_retest_no_order(self):
        a,f,ts,c=self.fixture()
        a[12:,:4]=[99.7,99.75,99.65,99.7]
        self.assertEqual(v.wait_entry(a,ts,c)[1],'no_retest')

    def test_failed_breakout_cancels_order(self):
        a,f,ts,c=self.fixture()
        a[12:36,:4]=[99.7,99.75,99.65,99.7]
        a[36:48,:4]=[100.5,100.55,100.45,100.5]
        self.assertEqual(v.wait_entry(a,ts,c)[1],'breakout_failed_before_entry')

if __name__=='__main__': unittest.main()
