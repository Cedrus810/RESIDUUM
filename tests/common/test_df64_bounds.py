"""Compare the actual host header with exact rational references, CPU only."""
from fractions import Fraction as Q
from pathlib import Path
import math
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/reference"))
from df64_bounds import Bound, UnsupportedRange

PROBE = r"""
#include <residuum/df64.cuh>
#include <cstdio>
using residuum::df64;
void emit(df64 x) { std::printf("%a %a %a ", x.hi, x.lo, x.to_double()); }
int main() {
    double a, b, c;
    while (std::scanf("%la%la%la", &a, &b, &c) == 3) {
        df64 x(a), y(b), z(c);
        emit(x); emit(x+y); emit(x-y); emit(x*y); emit(residuum::fma(x,y,z));
        emit((x*y)+z);
        auto t = x;
        for (int i=0; i<4; ++i) t = residuum::fma(t,y,z);
        emit(t);
        std::puts("");
    }
}
"""


def expressions(x, y, z, fma):
    t = x
    for _ in range(4):
        t = fma(t, y, z)
    return x, x+y, x-y, x*y, fma(x,y,z), x*y+z, t


class TestBounds(unittest.TestCase):
    def test_decision(self):
        a = Bound.input(1)
        t = a
        for i in range(1, 17):
            t = t.fma(a, a)
            if i in (4, 16):
                self.assertEqual(t.accepts("1e-11"), i == 4)
        with self.assertRaises(UnsupportedRange):
            Bound.input(2**127)
        with self.assertRaises(UnsupportedRange):
            Bound.input(2**75)*Bound.input(2**60)
        with self.assertRaises(UnsupportedRange):
            Bound.input(2**120)+a
        self.assertTrue(Bound.input(0).accepts(0))

    def test_header(self):
        rng = random.Random(20261227)
        cases = [(0.,0.,0.), (1.,-1.,1.), (1.+2**-25,1.-2**-25,-1.)]
        for k in (-1074,-151,-150,-149,-126,-100,-75,-74,-73,0,40,100):
            x = 2.**k
            for a in (math.nextafter(x,0.), x, math.nextafter(x,math.inf), 1.23456789*x):
                cases.append((a,-0.5,a/2))
        for _ in range(120):
            x, y = (math.ldexp(rng.uniform(-1,1),rng.randint(-100,18)) for _ in range(2))
            cases.extend([(x,y,-x*y), (x,-x,rng.uniform(-1,1))])
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"probe"
            subprocess.run(["c++","-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",
                            "-I",str(ROOT/"include"),"-x","c++","-","-o",str(exe)],
                           input=PROBE,text=True,check=True)
            data = "".join(" ".join(v.hex() for v in row)+"\n" for row in cases)
            rows = subprocess.check_output([exe],input=data,text=True).splitlines()
        self.assertEqual(len(rows), len(cases))
        for case, row in zip(cases, rows):
            values = [Q(float.fromhex(v)) for v in row.split()]
            bounds = expressions(*(Bound.input(abs(v)) for v in case), Bound.fma)
            ideals = expressions(*map(Q,case), lambda x,y,z: x*y+z)
            self.assertEqual(len(values), 3*len(bounds))
            for i,(b,ref) in enumerate(zip(bounds, ideals)):
                with self.subTest(case=case, expression=i):
                    h,l,out = values[3*i:3*i+3]
                    self.assertLessEqual(abs(h), b.hi)
                    self.assertLessEqual(abs(l), b.lo)
                    self.assertLessEqual(abs(h+l-ref), b.error)
                    self.assertLessEqual(abs(out-ref), b.output_error())


if __name__ == "__main__":
    unittest.main()
