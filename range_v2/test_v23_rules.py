import unittest
import numpy as np
import pandas as pd
import v23_rules as v

class V23Tests(unittest.TestCase):
    def fixture(self,steps):
        p=100.; rows=[]
        for d in steps:
            end=p+d
            for k in range(12):
                o=p+d*k/12; close=p+d*(k+1)/12
                rows.append([o,max(o,close)+.02,min(o,close)-.03,close,1000.,500.])
            p=end
        return pd.DataFrame(rows,columns=v.s.COLS,index=np.arange(len(rows),dtype=np.int64)*5000)

    def test_qualified_and_no_duplicate(self):
        b=self.fixture([.2,.2,.2,.2,-.1]*4+[.2,.2])
        c=v.signals(b,pd.DataFrame(),pd.DataFrame())[4]
        self.assertEqual(list(c),[239])
        self.assertEqual(c[239][1]['bullish_count'],16)
        self.assertAlmostEqual(c[239][1]['streak_return'],.028)
        self.assertAlmostEqual(c[239][0],.03)
        self.assertEqual(v.signals(b.iloc[:239],pd.DataFrame(),pd.DataFrame())[4],{})

    def test_filters(self):
        for steps in ([.05]*20,[.3]*15+[-.1]*5):
            self.assertEqual(v.signals(self.fixture(steps),pd.DataFrame(),pd.DataFrame())[4],{})

    def test_cross_day(self):
        b=self.fixture([.2,.2,.2,.2,-.1]*4+[.2,.2])
        _,_,m,tail,c,_=v.signals(b.iloc[:19*12],pd.DataFrame(),pd.DataFrame())
        self.assertEqual(c,{})
        _,_,_,_,c,_=v.signals(b.iloc[19*12:],tail,m)
        self.assertEqual(list(c),[23])
        _,_,m,tail,c,_=v.signals(b.iloc[:20*12],pd.DataFrame(),pd.DataFrame())
        self.assertEqual(list(c),[239])
        self.assertEqual(v.signals(b.iloc[20*12:],tail,m)[4],{})

    def test_unchanged_stop(self):
        x=v.Position(100.,0,.1,{})
        self.assertAlmostEqual(x.initial_stop,99.88)
        self.assertEqual(v.ALPHA,.25)

if __name__=='__main__': unittest.main()
