import unittest
import numpy as np
import v21_rules as v

class V21Tests(unittest.TestCase):
    def test_universe(self):
        self.assertEqual(len(v.SYMS),37)
        self.assertEqual(len(v.GROUPS),19)
        self.assertFalse(set(v.SYMS)&{'BTC','ETH','BNB'})
        self.assertEqual([c['observe'] for c in v.CONFIGS],[1,2])

    def test_prior_volatility(self):
        m=np.tile([104.,96.,100.],(1441,1))
        t=np.arange(len(m),dtype=np.int64)*60000
        self.assertIsNotNone(v.volatility_filter(m,t,1440,99.,101.))
        self.assertIsNone(v.volatility_filter(m,t,1440,99.6,100.4))
        m[:1440]=[102.,98.,100.]
        m[1440]=[150.,50.,100.]
        self.assertIsNone(v.volatility_filter(m,t,1440,99.,101.))

    def fixture(self,n):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(900,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        f=np.tile([.8,1.2,.5,1.,.6,.8,.0001],(900,1))
        x=v.SearchCampaign(101.,int(ts[180]),100.,102.,60,{},v.CONFIGS[n-1])
        x.winner=1; x.unlock_time=int(ts[180]); x.unlock_raw=102.
        x.stop=x.initial_stop=101.5; x.close(-1,102.,int(ts[180]))
        a[180:192,:4]=[102.,102.12,101.99,102.10]
        a[192:204,:4]=[102.11,102.30,102.10,102.28]
        return x,a,f,ts

    def test_observation(self):
        for n in (1,2):
            x,a,f,ts=self.fixture(n)
            for k in range(180,180+n*12-1):
                self.assertIsNone(x.step(a,f,ts,k))
                self.assertEqual(x.stop,101.5)
            self.assertIsNone(x.step(a,f,ts,180+n*12-1))
            self.assertEqual(x.observed,n)
            self.assertGreater(x.stop,101.5)

    def test_stop_during_observation(self):
        x,a,f,ts=self.fixture(2)
        a[180,:4]=[102.,102.1,101.4,101.6]
        z=x.step(a,f,ts,180)
        self.assertEqual(z['reason'],'initial_stop')
        self.assertEqual(z['alpha_updates'],0)

if __name__=='__main__': unittest.main()
