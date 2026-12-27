#!/usr/bin/env python3
"""Moduli for the 2M complex product (ADR-0015): pairwise coprime, odd, every prime factor
1 mod 4, so that g^2 = -1 (mod p) has a solution. At most 255 and at least 17, as the encoders
need. For every size the set with the largest product.

    generate_gaussian.py gen OUT.h       writes and verifies
    generate_gaussian.py verify          recomputes everything and compares with the header
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "reference"))
sys.path.insert(0, str(HERE.parent))
from generate_basis import limbs32  # noqa: E402
from residuum_ref.rns import Basis  # noqa: E402

HEADER = HERE.parents[2] / "src/arithmetic/rns/generated/gaussian_tables.h"
LOW, HIGH, MODULI, LIMBS = 17, 255, 24, 7 # MODULI, LIMBS: the arrays of basis::Table
PRIMES = [p for p in range(5, HIGH + 1) if p % 4 == 1 and all(p % d for d in range(2, int(p**.5) + 1))]


def root(p):
    """The smallest g with g^2 = -1 (mod p), or None."""
    return next((g for g in range(1, p) if (g * g + 1) % p == 0), None)


def candidates():
    """Allowed modulus with the largest value for every set of primes (bit mask)."""
    best = {}
    for m in range(LOW, HIGH + 1, 2):
        if root(m) is not None:
            mask = sum(1 << i for i, p in enumerate(PRIMES) if m % p == 0)
            best[mask] = max(best.get(mask, 0), m)
    return best


def optimal_sets():
    """{s: moduli} with the largest product, by dynamic programming over the primes. Primes
    above 255 / 5 can only stand alone, so only the small ones need subsets."""
    small = [i for i, p in enumerate(PRIMES) if p * PRIMES[0] <= HIGH]
    limit = 1 << (small[-1] + 1)
    options = {k: m for k, m in candidates().items() if k < limit}
    state = {0: {0: (0.0, ())}} # used primes -> count -> (log2 of the product, moduli)
    for i in small:
        new = {}
        def offer(mask, count, value):
            slot = new.setdefault(mask, {})
            if count not in slot or slot[count][0] < value[0]:
                slot[count] = value
        for mask, counts in state.items():
            for count, value in counts.items():
                offer(mask, count, value)
                if mask >> i & 1:
                    continue
                for k, m in options.items():
                    if k & -k == 1 << i and not k & mask:
                        offer(mask | k, count + 1, (value[0] + math.log2(m), value[1] + (m,)))
        state = new
    few = {}
    for counts in state.values():
        for count, value in counts.items():
            if count not in few or few[count][0] < value[0]:
                few[count] = value
    large = sorted((p for p in PRIMES if p * PRIMES[0] > HIGH), reverse=True)
    out = {}
    for s in range(2, MODULI + 1):
        sets = [value[1] + tuple(large[:s - c]) for c, value in few.items() if 0 <= s - c <= len(large)]
        if sets:
            out[s] = sorted(max(sets, key=math.prod), reverse=True)
    return out


def check(moduli):
    for i, p in enumerate(moduli):
        assert p % 2 and LOW <= p <= HIGH
        assert all(q % 4 == 1 for q in range(2, p + 1) if p % q == 0 and all(q % d for d in range(2, q)))
        assert pow(root(p), 2, p) == p - 1
        assert all(math.gcd(p, q) == 1 for q in moduli[:i])


def emit():
    words = lambda x: ", ".join(f"0x{v:08x}u" for v in limbs32(x, LIMBS))
    L = ["// 由 tools/generate_basis/generate_gaussian.py 生成，勿手改。", "#pragma once",
         '#include "basis_tables.h"', "namespace residuum::basis {"]
    sets = optimal_sets()
    assert list(sets) == list(range(2, max(sets) + 1))
    roots = []
    for s, moduli in sets.items():
        check(moduli)
        b = Basis(moduli)
        assert b.crt_e_limbs <= LIMBS
        for l, w in enumerate(b.weights):
            assert all(w % p == (j == l) for j, p in enumerate(moduli))
        L += [f"inline constexpr Table kG{s} = {{", f"  {s}, {b.P.bit_length()}, {b.crt_e_limbs},",
              "  {" + ", ".join(f"{p}u" for p in moduli) + "},",
              "  {" + ", ".join(f"{k}u" for k in b.safe_k) + "},", "  {" + words(b.P) + "},", "  {"]
        L += ["    {" + words(w) + "}," for w in b.weights] + ["  }", "};"]
        roots.append("  {" + ", ".join(f"{root(p)}u" for p in moduli) + "},")
    L += [f"inline constexpr int kMaxGaussian = {max(sets)};",
          "inline constexpr const Table* kGaussianTables[] = {" + ", ".join(f"&kG{s}" for s in sets) + "};",
          "// g with g^2 = -1 (mod p), for the moduli of kGaussianTables[s - 2]",
          "inline constexpr uint32_t kGaussianRoots[][kMaxModuli] = {"] + roots + ["};",
          "}  // namespace residuum::basis"]
    return "\n".join(L) + "\n", sets


if __name__ == "__main__":
    text, sets = emit()
    if sys.argv[1] == "gen":
        Path(sys.argv[2]).write_text(text)
        for s, m in sets.items():
            print(f"s={s:2d} {math.log2(math.prod(m)):6.1f} bits  {m}")
    else:
        assert HEADER.read_text() == text, "the header is out of date"
        print(f"verified {len(sets)} Gaussian tables OK")
