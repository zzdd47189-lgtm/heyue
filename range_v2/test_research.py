import unittest
from unittest.mock import patch
import numpy as np
import research as r
import strategy as s
class ResearchTests(unittest.TestCase):
    def tearDown(self): r.weights(.5)
    def test_weights(self):
        for w in r.WEIGHTS:
            r.weights(w); self.assertAlmostEqual(s.W.sum(),1); self.assertAlmostEqual(s.SW.sum(),1); self.assertEqual(s.W[0],w); self.assertEqual(s.SW[0],w)
    def test_portfolio_selection_and_lockout(self):
        y1=np.array([[.01,0,1,0,0,.01]]); y2=np.array([[-.01,1,0,0,1,-.01]])
        c1={'d':1,'rank':1}; c2={'d':-1,'rank':2}; c3={'d':1,'rank':3}
        def choose(model,c): return {'grid':0,'rank':c['rank'],'stop_prob':.3}
        rows=[(1000,'A',c1,y1),(1000,'B',c2,y2),(2000,'C',c3,y1)]
        with patch.object(s,'choose',side_effect=choose): df,stats=r.portfolio(rows,None)
        self.assertEqual(stats['trades'],1); self.assertEqual(df.symbol.iloc[0],'B'); self.assertLess(stats['sum_net'],0)
if __name__=='__main__':unittest.main()
