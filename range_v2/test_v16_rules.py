import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import v16_rules as v

class V16Tests(unittest.TestCase):
    def fixture(self,n=1600):
        a=np.tile([101.,101.05,100.95,101.,1000.,500.],(n,1))
        ts=np.arange(n,dtype=np.int64)*5000
        f=np.zeros((n,7))
        return a,f,ts

    def test_no_locked_timeout(self):
        a,f,ts=self.fixture()
        x=v.Campaign(101.,int(ts[180]),100.,102.,60,{})
        with patch.object(v,'momentum',return_value=(90.,True)):
            for k in range(180,1000):
                self.assertIsNone(x.step(a,f,ts,k))
        self.assertIsNone(x.winner)
        self.assertGreater(x.last_time-x.t,3600000)

    def test_relaxed_single_close_with_momentum(self):
        a,f,ts=self.fixture()
        a[600:612,:4]=[101.8,102.12,101.8,102.1]
        a[612:,:4]=[102.1,102.15,102.08,102.1]
        with patch.object(v,'momentum',return_value=(55.,True)):
            self.assertTrue(v.momentum_break(a,f,ts,611,100.,102.,1))
        with patch.object(v,'momentum',return_value=(54.,True)):
            self.assertFalse(v.momentum_break(a,f,ts,611,100.,102.,1))
        a[600:612,4]=900.
        with patch.object(v,'momentum',return_value=(90.,True)):
            self.assertFalse(v.momentum_break(a,f,ts,611,100.,102.,1))

    def test_state_cross_midnight_no_close(self):
        a,f,ts=self.fixture()
        ts+=86400000-int(ts[800])
        b=pd.DataFrame(a,columns=v.s.COLS,index=ts)
        x=v.Campaign(101.,int(ts[720]),100.,102.,60,{})
        tail=b.iloc[:720]; history=pd.DataFrame()
        rows,ct,m,tail,state=v.process_day(b.iloc[720:800],tail,history,(x,None),'TEST')
        self.assertEqual(rows,[])
        self.assertIs(state[0],x)
        rows,ct,m,tail,state=v.process_day(b.iloc[800:1200],tail,m,state,'TEST')
        self.assertEqual(rows,[])
        self.assertIs(state[0],x)
        self.assertGreater(x.last_time-x.t,1800000)

    def test_missing_data_censored(self):
        a,f,ts=self.fixture()
        x=v.Campaign(101.,0,100.,102.,60,{})
        z=x.finish(101.,5000,'sample_end_censored',True)
        self.assertIsNone(z['net'])
        self.assertAlmostEqual(z['marked_net'],-.0028,places=6)

if __name__=='__main__': unittest.main()
