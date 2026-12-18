import csv
import itertools
import math
import unittest
import ceilings as c


class Ceilings(unittest.TestCase):
    def test_l3_minimum(self):
        tables=c.products()
        for k,q in itertools.product(c.KS,(53,54,56)):
            s=c.channels(tables,k,q)
            def bits(n):
                return (((tables[n]-1)//(2*k)).bit_length()-1)//2
            self.assertLess(bits(s-1),q)
            self.assertGreaterEqual(bits(s),q)

    def test_slice_minimum(self):
        for k,q,w in itertools.product(c.KS,(53,54,56),(24,31,63)):
            cost,kc,beta,d=c.slice_cost(k,q,w,w//2,1,8)
            self.assertLessEqual(kc*4**beta,2**w)
            self.assertEqual(d,math.ceil(q/beta))
            candidates=[]
            for h in range(1,k+1):
                b=(w-(h-1).bit_length())//2
                digits=math.ceil(q/b)
                candidates.append(digits*(digits+1)/2*(1+8*math.ceil(k/h)/k))
            self.assertAlmostEqual(cost,min(candidates))

    def test_output(self):
        with (c.OUT/'ceilings.csv').open() as f:
            reader=csv.DictReader(f)
            self.assertEqual(len(set(reader.fieldnames)),len(reader.fieldnames))
            rows=list(reader)
        self.assertEqual(len(rows),702)
        for _,group in itertools.groupby(rows,lambda r:(r['K'],r['q'],r['f'])):
            group=list(group)
            self.assertEqual(len(set(r['node'] for r in group)),13)
            rates=[float(r['ceiling']) for r in group]
            self.assertEqual(rates,sorted(rates,reverse=True))
            for r in group:
                self.assertAlmostEqual(float(r['rate'])/float(r['cost']),float(r['ceiling']))
                if r['moduli']:
                    mods=list(map(int,r['moduli'].split()))
                    self.assertEqual(math.lcm(*mods),math.prod(mods))
                    self.assertLess(int(r['kc'])*(max(mods)//2)**2,2**63)


if __name__=='__main__':
    unittest.main()
