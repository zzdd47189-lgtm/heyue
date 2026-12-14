import unittest
import numpy as np
import pandas as pd
import v22_rules as v

class V22Tests(unittest.TestCase):
    def fixture(self,n=22):
        rows=[]
        for j in range(n):
            p=100+j*.1
            for k in range(12):
                o=p+k*.1/12
                rows.append([o,o+.02,o-.03,o+.1/12,1000.,500.])
        return pd.DataFrame(rows,columns=v.s.COLS,index=np.arange(len(rows),dtype=np.int64)*5000)

    def test_first_twenty_only_and_no_future(self):
        b=self.fixture()
        a,ts,m,tail,candidates,longest=v.signals(b,pd.DataFrame(),pd.DataFrame())
        self.assertEqual(list(candidates),[239])
        self.assertEqual(longest,22)
        self.assertAlmostEqual(candidates[239][0],.03)
        self.assertTrue(candidates[239][1]['all_closes_rising'])
        q=b.iloc[:239]
        self.assertEqual(v.signals(q,pd.DataFrame(),pd.DataFrame())[4],{})

    def test_stop_and_trailing(self):
        x=v.Position(100.,0,.1,{})
        self.assertAlmostEqual(x.initial_stop,99.88)
        a=np.tile([100.,100.6,99.95,100.5,1000.,500.],(24,1))
        ts=np.arange(24,dtype=np.int64)*5000
        # Start at second minute with an already completed previous candle.
        x=v.Position(100.,60000,.1,{})
        a[:12,3]=99.9
        for k in range(12,24):
            self.assertIsNone(x.step(a,ts,k))
        self.assertAlmostEqual(x.stop,99.95+.25*(100.6-99.95))
        self.assertTrue(x.trailing)
        y=v.Position(100.,0,.1,{})
        a[0,:4]=[100.,100.1,99.8,99.9]
        self.assertEqual(y.step(a,ts,0)['reason'],'initial_stop')

    def test_split_signal(self):
        b=self.fixture()
        p=b.iloc[:19*12]; q=b.iloc[19*12:]
        _,_,m,tail,c,_=v.signals(p,pd.DataFrame(),pd.DataFrame())
        self.assertEqual(c,{})
        _,_,_,_,c,_=v.signals(q,tail,m)
        self.assertEqual(list(c),[23])

if __name__=='__main__': unittest.main()
