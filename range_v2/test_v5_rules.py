import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import v5_rules as v

class RulesTests(unittest.TestCase):
    def test_extreme_wick_not_dominant(self):
        d=[.10,.15,.20,.25,.90]
        w=[.20,.30,.25,.20,.05]
        chosen=min(v.stop_candidates(d,w,.8,.001),key=lambda x:x[2])
        self.assertAlmostEqual(chosen[0],.251)
        self.assertAlmostEqual(chosen[1],.95)

    def test_completed_trend_only(self):
        # Last 15-minute bucket is not complete; its huge move must not enter trend.
        idx=np.arange(50)*60000
        m=pd.DataFrame({'close':np.r_[np.ones(45)*100,np.ones(5)*1000]},index=idx)
        self.assertAlmostEqual(v.trend(m,15),0.)

    def test_portfolio_selection_ignores_future_return(self):
        rows=[dict(t=0,d=1,direction=80,direction_pass=True,momentum=65,rr=2,symbol='A',net=-.01,exit_time=100,reason='initial_stop',breakout=False),
              dict(t=0,d=1,direction=75,direction_pass=True,momentum=70,rr=3,symbol='B',net=.05,exit_time=100,reason='trail',breakout=True)]
        df,st=v.portfolio(rows,True)
        self.assertEqual(df.symbol.iloc[0],'A')
        self.assertAlmostEqual(st['sum_net'],-.01)

    def test_numpy_timestamp_first_candidate(self):
        start=1760000040000//60000*60000
        idx=start+np.arange(730,dtype=np.int64)*5000
        b=pd.DataFrame({'open':100.,'high':100.,'low':100.,'close':100.,'quote':1000.,'buy':500.},index=idx)
        history=pd.DataFrame({'high':100.,'low':100.,'close':100.,'quote':12000.,'buy':6000.},index=start+np.arange(-4320,0,dtype=np.int64)*60000)
        f=pd.DataFrame(np.ones((len(b),7)),index=b.index)
        with patch.object(v.s,'features',return_value=f), patch.object(v.s,'ranges',return_value=(1,99.,101.,10)), patch.object(v,'context',return_value={'direction':50.}):
            rows,counts,_=v.events(b,history,'TESTUSDT')
        self.assertEqual(rows,[])
