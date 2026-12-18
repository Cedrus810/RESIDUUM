#!/usr/bin/env python3
"""Verify 4096 sampled GPU outputs (Native, cuBLAS-Emu, RESIDUUM V0) against
exact dyadic arithmetic C* = RN_even(A @ B) using residuum_ref.binary64."""

import glob
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../tools/reference"))
from residuum_ref import binary64 as b64
from residuum_ref.gemm import exact_gemm_bits, ulp_distance


def exact_dyadic_submatrix(A_sub: np.ndarray, B_sub: np.ndarray):
    """Compute exact dyadic C* = RN_even(A_sub @ B_sub) and exact |A_sub|@|B_sub|
    in arbitrary-precision integers (mathematically identical to exact_gemm_bits,
    pre-decoding rows/cols once for speed on K=4096..8192)."""
    S, K = A_sub.shape
    a_bits = A_sub.view(np.uint64)
    b_bits = B_sub.view(np.uint64)

    # Decode each row of A and col of B into common exponent (exact integer vector!)
    row_int = []
    row_e0 = []
    for r in range(S):
        dec = [b64.decode(int(v)) for v in a_bits[r]]
        nz = [e for sm, e in dec if sm != 0]
        if not nz:
            row_int.append([0] * K)
            row_e0.append(0)
        else:
            e0 = min(nz)
            row_int.append([sm << (e - e0) if sm != 0 else 0 for sm, e in dec])
            row_e0.append(e0)

    col_int = []
    col_e0 = []
    for c in range(S):
        dec = [b64.decode(int(v)) for v in b_bits[:, c]]
        nz = [e for sm, e in dec if sm != 0]
        if not nz:
            col_int.append([0] * K)
            col_e0.append(0)
        else:
            e0 = min(nz)
            col_int.append([sm << (e - e0) if sm != 0 else 0 for sm, e in dec])
            col_e0.append(e0)

    c_star_bits = np.zeros((S, S), dtype=np.uint64)
    c_star_exact = np.empty((S, S), dtype=object)
    ab_exact = np.empty((S, S), dtype=object)
    e_total = np.zeros((S, S), dtype=np.int64)

    for r in range(S):
        ri = row_int[r]
        re0 = row_e0[r]
        for c in range(S):
            ci = col_int[c]
            ce0 = col_e0[c]
            s_val = sum(a * b for a, b in zip(ri, ci))
            ab_val = sum(abs(a) * abs(b) for a, b in zip(ri, ci))
            et = re0 + ce0
            c_star_bits[r, c] = b64.pack_rne(s_val, et)
            c_star_exact[r, c] = s_val
            ab_exact[r, c] = ab_val
            e_total[r, c] = et

    return c_star_bits, c_star_exact, ab_exact, e_total


def rel_err_exact(got_bit: int, s_exact: int, ab_exact: int, e_tot: int) -> float:
    if ab_exact == 0:
        return 0.0 if got_bit in (0, 1 << 63) else float("inf")
    gm, ge = b64.decode(int(got_bit))
    if ge >= e_tot:
        diff = abs((gm << (ge - e_tot)) - s_exact)
        denom = ab_exact
    else:
        shift = e_tot - ge
        diff = abs(gm - (s_exact << shift))
        denom = ab_exact << shift
    # Convert exact integer ratio diff / denom to float safely
    if diff == 0:
        return 0.0
    bl = max(diff.bit_length(), denom.bit_length())
    if bl > 900:
        sh = bl - 900
        return float(diff >> sh) / float(denom >> sh)
    return float(diff) / float(denom)


def verify_file(path: str):
    with open(path, "rb") as f:
        hdr = np.fromfile(f, dtype=np.int64, count=2)
        N, S = int(hdr[0]), int(hdr[1])
        A_sub = np.fromfile(f, dtype=np.float64, count=S * N).reshape(S, N)
        B_sub = np.fromfile(f, dtype=np.float64, count=N * S).reshape(N, S)
        Cn = np.fromfile(f, dtype=np.float64, count=S * S).reshape(S, S)
        Ce = np.fromfile(f, dtype=np.float64, count=S * S).reshape(S, S)
        Cv = np.fromfile(f, dtype=np.float64, count=S * S).reshape(S, S)

    # Cross-check exact_dyadic_submatrix against exact_gemm_bits on 4x4 corner
    ref_4x4 = exact_gemm_bits(A_sub[:4, :], B_sub[:, :4])
    c_star_bits, c_exact, ab_exact, e_tot = exact_dyadic_submatrix(A_sub, B_sub)
    assert np.array_equal(ref_4x4, c_star_bits[:4, :4]), "exact_dyadic_submatrix != exact_gemm_bits!"

    results = {}
    for name, mat in [("Native", Cn), ("cuBLAS-Emu", Ce), ("V0(s=16)", Cv)]:
        bits = mat.view(np.uint64)
        max_ulp = 0
        exact_cnt = 0
        le1_cnt = 0
        max_enorm = 0.0
        for r in range(S):
            for c in range(S):
                gb = int(bits[r, c])
                tb = int(c_star_bits[r, c])
                u = ulp_distance(gb, tb)
                if u > max_ulp:
                    max_ulp = u
                if u == 0:
                    exact_cnt += 1
                if u <= 1:
                    le1_cnt += 1
                en = rel_err_exact(gb, c_exact[r, c], ab_exact[r, c], int(e_tot[r, c]))
                if en > max_enorm:
                    max_enorm = en
        results[name] = (max_ulp, exact_cnt, le1_cnt, max_enorm)

    base = os.path.basename(path)
    print(f"{base:<28} (4096 pts vs exact_gemm_bits):")
    for name in ("Native", "cuBLAS-Emu", "V0(s=16)"):
        mu, ec, l1, me = results[name]
        print(f"  {name:<11} max_ulp={mu:<9d} exact={ec:4d}/4096  <=1ULP={l1:4d}/4096  max_e_norm={me:.3e}")


def main():
    dump_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/residuum_abook_samples"
    files = sorted(glob.glob(os.path.join(dump_dir, "sample_*.bin")))
    assert files, f"No sample_*.bin found in {dump_dir}"
    for p in files:
        verify_file(p)
    print("EXACT_GEMM 4096-POINT VERIFICATION COMPLETE")


if __name__ == "__main__":
    main()
