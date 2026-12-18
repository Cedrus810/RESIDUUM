"""G0 算术 oracle 测试（设计稿 §4、§7.2 的 RNS/舍入部分）。

运行：python3 -m unittest discover -s tests/integer_oracle -v
"""
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "reference"))
from residuum_ref import binary64 as b64  # noqa: E402
from residuum_ref import gen  # noqa: E402
from residuum_ref.crt import crt_e, crt_g  # noqa: E402
from residuum_ref.gemm import (PlanRejected, emulated_gemm, exact_gemm_bits,  # noqa: E402
                               exact_product, plan_bits, quantization_bound, ulp_distance)
from residuum_ref.quantize import quantize_vector, rn_scale  # noqa: E402
from residuum_ref.rns import INT32_MAX, Basis, centered, generate_moduli, modular_gemm, safe_k  # noqa: E402

B16 = Basis(generate_moduli(16))


class TestBinary64(unittest.TestCase):
    def test_roundtrip_all_classes(self):
        rnd = random.Random(1)
        for _ in range(20000):
            bits = rnd.getrandbits(64)
            if b64.classify(bits) in ("inf", "nan"):
                with self.assertRaises(ValueError):
                    b64.decode(bits)
                continue
            sm, e = b64.decode(bits)
            self.assertEqual(Fraction(sm) * Fraction(2) ** e, Fraction(b64.from_bits(bits)))
            if sm:
                self.assertEqual(b64.pack_rne(sm, e), bits)

    def test_subnormal_roundtrip(self):
        for frac in (1, 2, 3, (1 << 52) - 1, 1 << 51):
            for sign in (0, b64.SIGN_BIT):
                bits = sign | frac
                self.assertEqual(b64.pack_rne(*b64.decode(bits)), bits)

    def test_pack_vs_independent_oracle(self):
        rnd = random.Random(2)
        for _ in range(40000):
            z = rnd.getrandbits(rnd.randint(1, 200)) * rnd.choice((1, -1))
            e = rnd.randint(-1300, 1100)
            self.assertEqual(b64.pack_rne(z, e), b64.pack_rne_ref(z, e), (z, e))

    def test_ties_to_even(self):
        # 2^53 + 1 在两个可表示数正中间 -> 取偶（2^53）；2^53 + 3 -> 2^53 + 4
        self.assertEqual(b64.from_bits(b64.pack_rne((1 << 53) + 1, 0)), 2.0**53)
        self.assertEqual(b64.from_bits(b64.pack_rne((1 << 53) + 3, 0)), 2.0**53 + 4)
        # sticky 位打破平局
        self.assertEqual(b64.from_bits(b64.pack_rne(((1 << 53) + 1) * 4 + 1, -2)), 2.0**53 + 2)
        # 进位跨二进制幂：2^54 - 1 -> 2^54
        self.assertEqual(b64.from_bits(b64.pack_rne((1 << 54) - 1, 0)), 2.0**54)

    def test_subnormal_and_underflow(self):
        self.assertEqual(b64.pack_rne(1, -1074), 1)
        self.assertEqual(b64.pack_rne(1, -1075), 0)          # 半个最小 subnormal，平局取偶 -> 0
        self.assertEqual(b64.pack_rne(3, -1075), 2)          # 1.5 -> 2
        self.assertEqual(b64.pack_rne(3, -1076), 1)          # 0.75 -> 1
        self.assertEqual(b64.pack_rne(-1, -1074), b64.SIGN_BIT | 1)
        # subnormal 进位到最小 normal
        self.assertEqual(b64.pack_rne((1 << 53) - 1, -1075), 1 << 52)

    def test_overflow(self):
        self.assertEqual(b64.pack_rne(1, 1024), b64.INF_BITS)
        self.assertEqual(b64.pack_rne(-1, 1024), b64.SIGN_BIT | b64.INF_BITS)
        self.assertEqual(b64.from_bits(b64.pack_rne((1 << 53) - 1, 971)), sys.float_info.max)
        self.assertEqual(b64.pack_rne((1 << 54) - 1, 970), b64.INF_BITS)   # 舍入后上溢
        self.assertEqual(b64.pack_rne(0, 5), 0)


class TestQuantize(unittest.TestCase):
    def test_rn_scale_matches_fraction(self):
        rnd = random.Random(3)
        for _ in range(20000):
            sm = rnd.getrandbits(rnd.randint(1, 80)) * rnd.choice((1, -1))
            sh = rnd.randint(-90, 10)
            self.assertEqual(rn_scale(sm, sh), round(Fraction(sm) * Fraction(2) ** sh))

    def test_half_step_bound_and_range(self):
        rnd = random.Random(4)
        for _ in range(300):
            q = rnd.randint(2, 60)
            dec = [b64.decode(b64.to_bits(rnd.uniform(-1, 1) * 2.0 ** rnd.randint(-60, 60)))
                   for _ in range(17)] + [(0, 0)]
            ints, a, exact = quantize_vector(dec, q)
            for (sm, e), x in zip(dec, ints):
                err = abs(Fraction(x) * Fraction(2) ** a - Fraction(sm) * Fraction(2) ** e)
                self.assertLessEqual(err, Fraction(2) ** (a - 1))
                self.assertLessEqual(abs(x), 1 << q)
                if exact:
                    self.assertEqual(err, 0)

    def test_exact_row_not_inflated(self):
        ints, a, exact = quantize_vector([b64.decode(b64.to_bits(v)) for v in (3.0, -5.0, 0.0, 8.0)], 55)
        self.assertEqual((ints, a, exact), ([3, -5, 0, 8], 0, True))

    def test_subnormal_rows(self):
        dec = [b64.decode(b) for b in (1, 5, b64.SIGN_BIT | 7)]
        self.assertEqual(quantize_vector(dec, 50), ([1, 5, -7], -1074, True))


class TestRnsCrt(unittest.TestCase):
    def test_generated_bases(self):
        for s in range(2, 25):
            b = Basis(generate_moduli(s))
            for l, w in enumerate(b.weights):
                for j, p in enumerate(b.moduli):
                    self.assertEqual(w % p, int(j == l))

    def test_bad_basis_rejected(self):
        for bad in ([255, 85], [256, 255], [251, 1]):
            with self.assertRaises(ValueError):
                Basis(bad)

    def test_crt_e_g_agree_with_truth(self):
        rnd = random.Random(5)
        for s in (2, 5, 12, 16, 20, 24):
            b = Basis(generate_moduli(s))
            edge = [0, 1, -1, b.half, -b.half, b.half - 1, -b.half + 1,
                    (1 << 32) - 1, 1 << 32, -(1 << 32), (1 << 64) - 1, -(1 << 64)]
            vals = [v for v in edge if abs(v) <= b.half] + [rnd.randint(-b.half, b.half) for _ in range(3000)]
            for z in vals:
                res = [z % p for p in b.moduli]
                self.assertEqual(crt_e(b, res), z)
                self.assertEqual(crt_g(b, res), z)

    def test_crt_e_sum_fits_limbs(self):
        for s in range(2, 25):
            b = Basis(generate_moduli(s))
            worst = sum((p - 1) * w for p, w in zip(b.moduli, b.weights))
            self.assertLess(worst, 1 << (32 * b.crt_e_limbs))

    def test_extra_modulus_fault_detection(self):
        # 冗余模数只做故障检测：改坏一个 residue，结果必然变化
        z = 123456789012345678901234567890
        res = [z % p for p in B16.moduli]
        res[7] = (res[7] + 1) % B16.moduli[7]
        self.assertNotEqual(crt_e(B16, res), z)

    def test_centered_range(self):
        for p in B16.moduli:
            for x in range(-2 * p, 2 * p):
                r = centered(x, p)
                self.assertTrue(-(p - 1) // 2 <= r <= (p - 1) // 2 and (r - x) % p == 0)

    def test_safe_k_is_tight(self):
        for p in B16.moduli:
            r, k = (p - 1) // 2, safe_k(p)
            for sx, sy in ((1, 1), (-1, -1), (1, -1)):
                x = np.full((1, k + 1), sx * r, dtype=np.int8)
                y = np.full((k + 1, 1), sy * r, dtype=np.int8)
                got = modular_gemm(x[:, :k], y[:k], p, k)            # 恰好 safe_k 项：不溢出
                self.assertEqual(int(got[0, 0]), (sx * sy * r * r * k) % p)
                with self.assertRaises(OverflowError):               # 多一项就越界
                    modular_gemm(x, y, p, k + 1)
                got = modular_gemm(x, y, p, k)                       # 跨 chunk 则正确
                self.assertEqual(int(got[0, 0]), (sx * sy * r * r * (k + 1)) % p)
        self.assertEqual(INT32_MAX // (128 * 128), 131071)           # 设计稿 §4.3 的数字

    def test_modular_gemm_chunking(self):
        rng = np.random.default_rng(6)
        for p in (255, 251, 191):
            r = (p - 1) // 2
            x = rng.integers(-r, r + 1, (9, 301)).astype(np.int8)
            y = rng.integers(-r, r + 1, (301, 7)).astype(np.int8)
            truth = (x.astype(object) @ y.astype(object)) % p
            for chunk in (1, 32, 64, 300, 301, 4096):
                self.assertTrue((modular_gemm(x, y, p, chunk) == truth).all())


class TestGemmPipeline(unittest.TestCase):
    def cases(self):
        rng = np.random.default_rng(7)
        yield "uniform", gen.uniform(rng, 13, 40), gen.uniform(rng, 40, 9)
        yield "hpl", gen.hpl_like(rng, 8, 33), gen.hpl_like(rng, 33, 8)
        for ph in (0.5, 1, 2, 3, 4):
            yield f"phi{ph}", gen.phi(rng, 10, 32, ph), gen.phi(rng, 32, 11, ph)
        yield "rowscaled", gen.row_col_scaled(rng, 9, 24), gen.row_col_scaled(rng, 24, 9).copy()
        yield ("cancel",) + gen.cancellation(rng, 8, 32, 8)
        yield "sparse", gen.sparse(rng, 12, 30), gen.sparse(rng, 30, 12)
        yield "normal", rng.standard_normal((7, 16)), rng.standard_normal((16, 7))
        yield "rankdef", np.outer(gen.uniform(rng, 9, 1), gen.uniform(rng, 1, 20)), gen.uniform(rng, 20, 9)
        tiny = np.ldexp(gen.uniform(rng, 6, 16), -1040)               # 含 subnormal 输入
        yield "subnormal", tiny, gen.uniform(rng, 16, 6)
        yield "nearoverflow", np.ldexp(gen.uniform(rng, 5, 16), 600), np.ldexp(gen.uniform(rng, 16, 5), 420)
        z = gen.uniform(rng, 6, 16)
        z[2, :] = 0.0
        z[:, 3] = -0.0
        yield "zeros", z, gen.uniform(rng, 16, 6)

    def test_rns_matches_integer_oracle_and_bound(self):
        for name, A, B in self.cases():
            with self.subTest(name):
                r = emulated_gemm(A, B, B16, chunk=24)
                Zref = r["X"] @ r["Y"]                               # Python 大整数 oracle
                self.assertTrue((r["Z"] == Zref).all())
                bound = quantization_bound(A, B, r)
                truth = exact_product(A, B)
                for i in range(A.shape[0]):
                    for j in range(B.shape[1]):
                        approx = Fraction(int(r["Z"][i, j])) * Fraction(2) ** (r["a"][i] + r["b"][j])
                        self.assertLessEqual(abs(approx - truth[i][j]), bound[i][j])
                        # 输出舍入单独验证：对精确整数结果的一次 RNE
                        self.assertEqual(int(r["bits"][i, j]),
                                         b64.pack_rne_ref(int(r["Z"][i, j]), r["a"][i] + r["b"][j]))

    def test_exact_inputs_give_correctly_rounded_result(self):
        # 小整数输入无量化误差 -> 输出必须与精确参考逐位相同
        rng = np.random.default_rng(8)
        A = rng.integers(-2**20, 2**20, (11, 50)).astype(np.float64) * 2.0**-7
        B = rng.integers(-2**20, 2**20, (50, 6)).astype(np.float64) * 2.0**9
        r = emulated_gemm(A, B, B16)
        self.assertTrue(all(r["exact_a"]) and all(r["exact_b"]))
        self.assertTrue((r["bits"] == exact_gemm_bits(A, B)).all())

    def test_exact_reference_matches_numpy_on_exact_case(self):
        rng = np.random.default_rng(9)
        A = rng.integers(-1000, 1000, (6, 12)).astype(np.float64)
        B = rng.integers(-1000, 1000, (12, 5)).astype(np.float64)
        self.assertTrue((exact_gemm_bits(A, B) == (A @ B).view(np.uint64)).all())

    def test_uniform_error_in_ulps(self):
        rng = np.random.default_rng(10)
        A, B = gen.uniform(rng, 16, 64), gen.uniform(rng, 64, 16)
        r = emulated_gemm(A, B, B16)
        self.assertEqual((r["qa"], r["qb"]), (58, 59))               # s=16, K=64 的位数预算
        # q >= 54 且 [-1,1) 行内指数跨度有限时可能仍有量化；这里只要求误差在量化界内（上一个测试）
        # 并报告实际 ULP：对 [-1,1) 均匀输入，58/59 位定点应与精确参考逐位相同或差 1 ULP。
        self.assertLessEqual(int(ulp_distance(r["bits"], exact_gemm_bits(A, B)).max()), 1)

    def test_insufficient_p_rejected(self):
        rng = np.random.default_rng(11)
        A, B = gen.uniform(rng, 4, 16), gen.uniform(rng, 16, 4)
        small = Basis(generate_moduli(2))
        with self.assertRaises(PlanRejected):
            emulated_gemm(A, B, small, qa=20, qb=20)                 # 强行超出 P
        with self.assertRaises(PlanRejected):
            plan_bits(Basis([3, 5]), 16)                             # P 小到没有位数可分
        emulated_gemm(A, B, small)                                   # 自动位数则可证明

    def test_nonfinite_rejected(self):
        A = np.ones((2, 2))
        for bad in (np.nan, np.inf, -np.inf):
            B = np.ones((2, 2))
            B[0, 1] = bad
            with self.assertRaises(PlanRejected):
                emulated_gemm(A, B, B16)

    def test_large_k_crosses_safe_chunk(self):
        # K 超过最小 safe_k（133144）：极值同号输入，默认按每模 safe_k 分块
        K = 140000
        A = np.full((1, K), 127.0)
        B = np.full((K, 2), 127.0)
        B[:, 1] = -127.0
        r = emulated_gemm(A, B, B16)
        self.assertEqual([int(v) for v in r["Z"][0]], [127 * 127 * K, -127 * 127 * K])
        self.assertTrue((r["bits"] == exact_gemm_bits(A, B)).all())

    def test_ulp_distance_extremes(self):
        a = np.array([0x0000000000000000, 0x0000000000000000, 0x0000000000000001, 0x7fefffffffffffff], dtype=np.uint64)
        b = np.array([0x8000000000000000, 0x8000000000000001, 0x8000000000000001, 0xffefffffffffffff], dtype=np.uint64)
        self.assertEqual(ulp_distance(a, b).tolist(), [0, 1, 2, 2 * 0x7fefffffffffffff])

    def test_disjoint_outlier_quantization_bound(self):
        K = 64
        A = np.full((1, K), 1.0 + 2.0**-40, dtype=np.float64)
        A[0, 0] = 1e10
        B = np.full((K, 1), 1.0 + 2.0**-40, dtype=np.float64)
        B[0, 0] = 0.0
        r = emulated_gemm(A, B, B16)
        approx = Fraction(int(r["Z"][0, 0])) * Fraction(2) ** (r["a"][0] + r["b"][0])
        truth = exact_product(A, B)[0][0]
        bound = quantization_bound(A, B, r)[0][0]
        self.assertFalse(r["exact_a"][0])
        self.assertLessEqual(abs(approx - truth), bound)

    def test_carry_to_2q_threshold(self):
        dec = [b64.decode(b64.to_bits(2.0 - 2.0**-52)), b64.decode(b64.to_bits(2.0**-100))]
        ints52, _, _ = quantize_vector(dec, 52)
        ints53, _, _ = quantize_vector(dec, 53)
        self.assertEqual(max(abs(v) for v in ints52), 1 << 52)
        self.assertLess(max(abs(v) for v in ints53), 1 << 53)


if __name__ == "__main__":
    unittest.main()
