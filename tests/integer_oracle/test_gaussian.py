"""The 2M complex product (ADR-0015) in exact integers.  python3 -B tests/integer_oracle/test_gaussian.py"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/generate_basis"))
import generate_gaussian as g  # noqa: E402
from residuum_ref.rns import Basis, centered  # noqa: E402


class Gaussian(unittest.TestCase):
    def test_same_integers_as_four_products(self):
        rnd = random.Random(1)
        for s, moduli in g.optimal_sets().items():
            b = Basis(moduli)
            k = 7
            bits = (b.P.bit_length() - 2 - (2 * k).bit_length()) // 2
            for trial in range(20):
                top = 2**bits
                pick = lambda: rnd.choice((top, -top, rnd.randint(-top, top)))
                x = [(pick(), pick()) for _ in range(k)]
                y = [(pick(), pick()) for _ in range(k)]
                re = sum(a * c - b_ * d for (a, b_), (c, d) in zip(x, y))
                im = sum(a * d + b_ * c for (a, b_), (c, d) in zip(x, y))
                got = []
                for part in range(2):
                    total = 0
                    for p, w in zip(moduli, b.weights):
                        r = g.root(p)
                        plus = sum(centered(a + r * b_, p) * centered(c + r * d, p) for (a, b_), (c, d) in zip(x, y)) % p
                        minus = sum(centered(a - r * b_, p) * centered(c - r * d, p) for (a, b_), (c, d) in zip(x, y)) % p
                        half = (p + 1) // 2
                        total += w * ((plus + minus) * half % p if part == 0 else (plus + p - minus) * ((p - r) * half % p) % p)
                    total %= b.P
                    got.append(total - b.P if total > b.P // 2 else total)
                self.assertEqual(got, [re, im], (s, trial))

    def test_no_better_set_by_exchange(self):
        """No single modulus of a set can be replaced by a larger allowed one."""
        import math
        allowed = [m for m in range(g.LOW, g.HIGH + 1, 2) if g.root(m)]
        for s, moduli in g.optimal_sets().items():
            for i, p in enumerate(moduli):
                rest = moduli[:i] + moduli[i + 1:]
                for m in allowed:
                    if all(math.gcd(m, q) == 1 for q in rest):
                        self.assertLessEqual(m, p, (s, p))


if __name__ == "__main__":
    unittest.main()
