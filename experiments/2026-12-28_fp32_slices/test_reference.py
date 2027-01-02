import unittest
from fractions import Fraction
import numpy as np
import reference as ref


class Slices(unittest.TestCase):
    def test_digits_rebuild(self):
        x = np.random.default_rng(1).normal(size=(5, 40)).astype(np.float32)
        for b in (7, 8):
            d, e = ref.slices(x, 1, b)
            for i, j in np.ndindex(x.shape):
                v = sum(Fraction(int(d[k][i, j]), 2**(b*k)) for k in range(3))
                v *= Fraction(2)**int(e[i, 0])
                left = abs(Fraction(float(x[i, j])) - v)/Fraction(2)**int(e[i, 0])
                self.assertLessEqual(left, Fraction(1, 2**(2*b + 1)))

    def test_no_plus_128(self):
        for v in (.5, 127.5, 127.499, 128., 1.5):
            for b, top in ((8, 127), (7, 63), (7, 127)):
                d, _ = ref.slices(np.array([[v, -v, 64., .5, .498]], np.float32), 1, b, top=top)
                self.assertTrue(all(q.min() >= -128 and q.max() <= 127 for q in d), (v, b))

    def test_counterexample_of_the_plan(self):
        t = Fraction(1, 256)
        v = np.array([[float(1 - t - t*t)]], np.float32)
        self.assertEqual([int(d[0, 0]) for d in ref.slices(v, 1, 8)[0]], [64, -64, -64])
        r, s = ref.exact(v, v)
        c, _ = ref.multiply(v, v, "6")
        self.assertEqual(float(c[0, 0]), float(1 - 2*t - t*t))
        self.assertGreater(ref.contract_ratio(c, r, s)[0][0, 0], 1.3)
        self.assertAlmostEqual(float(abs(Fraction(float(c[0, 0])) - r[0, 0])), 1.19442e-7, delta=1e-12)
        self.assertLessEqual(ref.contract_ratio(ref.multiply(v, v, "9")[0], r, s)[0][0, 0], 1)

    def test_five_equals_six(self):
        g = np.random.default_rng(2)
        a = g.uniform(-1, 1, (6, 50)).astype(np.float32)
        x = g.uniform(-1, 1, (50, 7)).astype(np.float32)
        c6, _ = ref.multiply(a, x, "6", b=7, top=63)
        c5, _ = ref.multiply(a, x, "5", b=7, top=63)
        np.testing.assert_array_equal(c5, c6)

    def test_zero_identity_and_range(self):
        x = np.random.default_rng(3).integers(-100, 100, (9, 9)).astype(np.float32)
        np.testing.assert_array_equal(ref.multiply(np.eye(9), x, "9")[0], x)
        np.testing.assert_array_equal(ref.multiply(np.zeros((3, 9)), x, "6")[0], np.zeros((3, 9)))
        self.assertLess(ref.multiply(np.ones((1, 192)), np.ones((192, 1)))[1], 2**31)


if __name__ == "__main__":
    unittest.main()
