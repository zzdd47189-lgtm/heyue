import unittest
import v10_rules as old
import v11_rules as v
from test_v10_rules import V10Tests

class V11Tests(unittest.TestCase):
    def test_wider_both_sides_and_cap(self):
        for d,entry,rail,touch in [(1,100.2,100.,99.9),(-1,99.8,100.,100.1)]:
            width=2.
            baseline=(min(touch,rail-.10*width) if d==1 else max(touch,rail+.10*width))-d*max(.05*width,.0002*entry)
            stop=v.initial_stop(entry,rail,touch,width,d)
            self.assertGreater(d*(entry-stop),d*(entry-baseline))
            self.assertLessEqual(d*(entry-stop)/entry,v.s.MAXSTOP+1e-12)
        self.assertIsNone(v.initial_stop(101.,100.,99.9,2.,1))
        self.assertAlmostEqual(v.initial_stop(100.45,100.,99.9,2.,1),100.45*(1-v.s.MAXSTOP))

    def test_same_entry_and_wider_stop(self):
        a,f,ts,c=V10Tests().fixture()
        a[12:36,:4]=[99.7,99.75,99.65,99.7]
        a[36:48,:4]=[99.7,100.02,99.60,99.65]
        a[48:,:4]=[99.65,99.70,99.60,99.65]
        x,why=old.wait_entry(a,ts,c)
        y,why2=v.wait_entry(a,ts,c)
        self.assertEqual((why,why2),('pass','pass'))
        self.assertEqual(x[:2],y[:2])
        self.assertGreater(y[2],x[2])

if __name__=='__main__': unittest.main()
