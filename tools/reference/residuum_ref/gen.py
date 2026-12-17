"""测试矩阵生成器（设计稿 §7.2）。全部由显式 seed 的 numpy Generator 驱动。"""
import numpy as np


def uniform(rng, m, n):
    """均匀 [-1, 1)。"""
    return rng.uniform(-1.0, 1.0, (m, n))


def hpl_like(rng, m, n):
    """HPL 风格：均匀 [-0.5, 0.5)。"""
    return rng.random((m, n)) - 0.5


def phi(rng, m, n, phi_):
    """宽指数分布 (rand - 0.5) * exp(phi * randn)，Ozaki-II 论文的测试公式。
    尚未与 GEMMul8 的具体 commit 逐行对齐（设计稿 §7.2 的要求，M0 基线阶段再核）。
    """
    return (rng.random((m, n)) - 0.5) * np.exp(phi_ * rng.standard_normal((m, n)))


def row_col_scaled(rng, m, n, span=40):
    """行尺度不均：每行乘 2^randint(-span, span)。"""
    return uniform(rng, m, n) * np.ldexp(1.0, rng.integers(-span, span + 1, (m, 1)))


def cancellation(rng, m, k, n):
    """强消去：A = [U, U]，B = [V; -V(1+eps 扰动)]，A@B 远小于 |A||B|。k 须为偶数。"""
    h = k // 2
    U = uniform(rng, m, h)
    V = uniform(rng, h, n)
    A = np.hstack([U, U])
    B = np.vstack([V, -V * (1.0 + rng.integers(-4, 5, (h, n)) * 2.0**-50)])
    return A, B


def sparse(rng, m, n, density=0.1):
    return uniform(rng, m, n) * (rng.random((m, n)) < density)
