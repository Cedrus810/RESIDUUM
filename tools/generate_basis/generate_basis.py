#!/usr/bin/env python3
"""RNS basis 表的生成与独立验证（设计稿 §4.2）。

  generate_basis.py gen    --out DIR [--smin 2 --smax 24]   生成 basis_sNN.json + basis_tables.h
  generate_basis.py verify --dir DIR                        不依赖生成代码，重新验证 JSON

verify 检查：模数为奇数且 <=255、两两互素、P 与位数、CRT-E 权重的 delta 性质、
求和上界与 limb 数、Garner 逆元、每模 INT32 安全块长。
reduction 常数（Barrett/Montgomery 等）等 GPU 约减方案定下来后再加进表。
"""
import argparse
import json
import sys
from math import gcd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from residuum_ref.rns import Basis, generate_moduli  # noqa: E402


def limbs32(x: int, n: int):
    return [(x >> (32 * i)) & 0xFFFFFFFF for i in range(n)]


def build(s: int):
    b = Basis(generate_moduli(s))
    return {
        "s": s,
        "moduli": b.moduli,
        "P_hex": hex(b.P),
        "P_bits": b.P.bit_length(),
        "crt_e_bound_bits": b.crt_e_bound.bit_length(),
        "crt_e_limbs": b.crt_e_limbs,
        "weights_hex": [hex(w) for w in b.weights],
        "garner_inv": b.garner_inv,
        "safe_k": b.safe_k,
    }


def verify(t: dict):
    m, s = t["moduli"], t["s"]
    assert len(m) == s and len(set(m)) == s
    for i, p in enumerate(m):
        assert p % 2 == 1 and 3 <= p <= 255, p
        for q in m[:i]:
            assert gcd(p, q) == 1, (p, q)
    P = 1
    for p in m:
        P *= p
    assert P == int(t["P_hex"], 16) and P.bit_length() == t["P_bits"]
    w = [int(x, 16) for x in t["weights_hex"]]
    for l, wl in enumerate(w):
        assert 0 < wl < P
        for j, p in enumerate(m):
            assert wl % p == (1 if j == l else 0), (l, j)
    bound = P * sum(p - 1 for p in m)
    assert bound.bit_length() == t["crt_e_bound_bits"]
    assert t["crt_e_limbs"] * 32 >= bound.bit_length() > (t["crt_e_limbs"] - 1) * 32
    assert sum((p - 1) * wl for p, wl in zip(m, w)) < bound
    for i in range(s):
        for j in range(i + 1, s):
            assert (m[i] * t["garner_inv"][i][j]) % m[j] == 1
    for p, k in zip(m, t["safe_k"]):
        r = (p - 1) // 2
        assert k * r * r <= 2**31 - 1 < (k + 1) * r * r


def emit_header(tables, path: Path):
    smax = max(t["s"] for t in tables)
    lmax = max(t["crt_e_limbs"] for t in tables)
    L = ["// 由 tools/generate_basis/generate_basis.py 生成，勿手改。",
         "#pragma once", "#include <cstdint>", "",
         "namespace residuum::basis {",
         f"inline constexpr int kMaxModuli = {smax};",
         f"inline constexpr int kMaxLimbs = {lmax};",
         "struct Table {",
         "  int s; int p_bits; int crt_e_limbs;",
         "  uint32_t moduli[kMaxModuli];",
         "  uint32_t safe_k[kMaxModuli];",
         "  uint32_t P[kMaxLimbs];                    // little-endian uint32 limbs",
         "  uint32_t weights[kMaxModuli][kMaxLimbs];",
         "};", ""]
    for t in tables:
        n = lmax
        P = int(t["P_hex"], 16)
        fmt = lambda xs: ", ".join(f"0x{x:08x}u" for x in xs)
        L.append(f"inline constexpr Table kS{t['s']} = {{")
        L.append(f"  {t['s']}, {t['P_bits']}, {t['crt_e_limbs']},")
        L.append("  {" + ", ".join(f"{p}u" for p in t["moduli"]) + "},")
        L.append("  {" + ", ".join(f"{k}u" for k in t["safe_k"]) + "},")
        L.append("  {" + fmt(limbs32(P, n)) + "},")
        L.append("  {")
        for wh in t["weights_hex"]:
            L.append("    {" + fmt(limbs32(int(wh, 16), n)) + "},")
        L.append("  }")
        L.append("};")
    L.append("inline constexpr const Table* kTables[] = {"
             + ", ".join(f"&kS{t['s']}" for t in tables) + "};")
    L.append("}  // namespace residuum::basis")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--smin", type=int, default=2)
    g.add_argument("--smax", type=int, default=24)
    v = sub.add_parser("verify")
    v.add_argument("--dir", required=True)
    args = ap.parse_args()

    if args.cmd == "gen":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tables = [build(s) for s in range(args.smin, args.smax + 1)]
        for t in tables:
            verify(t)
            (out / f"basis_s{t['s']:02d}.json").write_text(json.dumps(t, indent=1) + "\n")
        emit_header(tables, out / "basis_tables.h")
        for t in tables:
            print(f"s={t['s']:2d}  P_bits={t['P_bits']:3d}  crt_e_limbs={t['crt_e_limbs']}  "
                  f"min_safe_k={min(t['safe_k'])}  moduli={t['moduli']}")
    else:
        files = sorted(Path(args.dir).glob("basis_s*.json"))
        if not files:
            sys.exit("no basis_s*.json found")
        for f in files:
            verify(json.loads(f.read_text()))
        print(f"verified {len(files)} basis tables OK")


if __name__ == "__main__":
    main()
