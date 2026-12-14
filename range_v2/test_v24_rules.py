import unittest
import numpy as np
import pandas as pd
import v23_rules as old
import v24_rules as v

class V24Tests(unittest.TestCase):
    def test_multipliers_and_minimum(self):
        self.assertEqual(v.MULTS,(1.2,2.,3.,4.,5.))
        for mult in v.MULTS:
            x=v.Position(100.,0,.1,{},mult)
            self.assertAlmostEqual(x.initial_stop,100.-mult*.1)
        self.assertAlmostEqual(v.Position(100.,0,0.,{},5.).initial_stop,99.98)

    def test_baseline_parity(self):
        a=np.tile([100.,100.6,99.95,100.5,1000.,500.],(36,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        a[:12,3]=99.9
        a[24,:4]=[100.,100.1,99.7,99.9]
        x=old.Position(100.,60000,.1,{})
        y=v.Position(100.,60000,.1,{},1.2)
        for k in range(12,36):
            p=x.step(a,ts,k); q=y.step(a,ts,k)
            self.assertEqual(x.stop,y.stop)
            if p is not None:
                self.assertEqual(q.pop('mult'),1.2)
                self.assertEqual(p,q)
                break
            self.assertIsNone(q)
        self.assertIsNotNone(p)

    def test_wider_stop_preserves_observation(self):
        a=np.tile([100.,100.6,99.8,100.5,1000.,500.],(24,1))
        ts=np.arange(len(a),dtype=np.int64)*5000
        a[:12,3]=99.9
        tight=v.Position(100.,60000,.1,{},1.2)
        wide=v.Position(100.,60000,.1,{},3.)
        self.assertEqual(tight.step(a,ts,12)['reason'],'initial_stop')
        for k in range(12,24):
            self.assertIsNone(wide.step(a,ts,k))
        self.assertTrue(wide.trailing)
        self.assertAlmostEqual(wide.stop,100.)

    def test_shared_signal_process_baseline(self):
        rows=[]
        p=100.
        for d in [.2,.2,.2,.2,-.1]*4+[.2,.2,-.6]:
            for k in range(12):
                o=p+d*k/12; close=p+d*(k+1)/12
                rows.append([o,max(o,close)+.02,min(o,close)-.03,close,1000.,500.])
            p+=d
        b=pd.DataFrame(rows,columns=v.s.COLS,index=np.arange(len(rows),dtype=np.int64)*5000)
        tail=pd.DataFrame(); hist=pd.DataFrame()
        prep=v.signals(b,tail,hist)
        x,ct,_,_,_=old.process(b,tail,hist,(None,None),'TEST')
        y,dt,_,_,_=v.process(prep,tail,(None,None),'TEST',1.2)
        self.assertEqual(ct,dt)
        self.assertGreater(len(x),0)
        for row in y: row.pop('mult')
        self.assertEqual(x,y)

if __name__=='__main__': unittest.main()
