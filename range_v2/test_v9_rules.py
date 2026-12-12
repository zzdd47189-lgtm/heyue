import unittest
import numpy as np
import v9_rules as v

class V9Tests(unittest.TestCase):
    def fixture(self):
        i=11; n=i+1+v.H
        a=np.tile([100.05,100.08,100.02,100.05,1000.,500.],(n,1))
        f=np.zeros((n,7))
        ts=np.arange(n,dtype=np.int64)*5000
        c=v.reverse_signal(dict(i=i,d=1,direction=65.,stop=99.8,L=100.,U=102.))
        return a,f,ts,c

    def test_structural_stop_uses_signal_data_only(self):
        a,f,ts,c=self.fixture()
        a[3,1]=100.45
        x,why=v.structural_entry(a,c)
        self.assertEqual(why,'pass')
        self.assertGreater(x[1],100.45)
        a[13:,1]=110.
        self.assertEqual((x,why),v.structural_entry(a,c))

    def test_ignore_seconds_reversal_and_hold_to_timeout(self):
        a,f,ts,c=self.fixture()
        f[12:,0:3]=1.
        x=v.simulate(a,f,ts,c)
        self.assertEqual(x['reason'],'timeout')
        self.assertEqual(x['exit_time']-int(ts[12]),v.H*5000)
        self.assertFalse(x['breakout'])

    def test_confirmed_breakout_then_failed_breakout(self):
        a,f,ts,c=self.fixture()
        a[12:36,:4]=[99.7,99.75,99.65,99.7]
        # Preserve the eligible next-bar entry before the simulated breakout.
        a[12,:4]=[100.05,100.06,99.65,99.7]
        a[36:60,:4]=[100.15,100.18,100.12,100.15]
        x=v.simulate(a,f,ts,c,False)
        self.assertIsNotNone(x['net'],x['reason'])
        self.assertTrue(x['breakout'])
        self.assertEqual(x['reason'],'failed_breakout')
        self.assertEqual(x['exit_time'],int(ts[60]))

    def test_structural_stop_preserves_hard_risk_cap(self):
        a,f,ts,c=self.fixture()
        a[3,1]=101.2
        self.assertEqual(v.structural_entry(a,c)[1],'structural_risk_reject')

if __name__=='__main__': unittest.main()
