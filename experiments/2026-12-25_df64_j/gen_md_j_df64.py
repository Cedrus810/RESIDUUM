#!/usr/bin/env python3
"""gen_md_j_df64.py unrolled_md_j.cu > unrolled_md_j_df64.cu

Rewrites the 12 unrolled J kernels (one density matrix) of gpu4pyscf v1.8.1: everything per
quartet, the caches in shared memory and the sums over a tile are residuum::df64; the centres and
exponents of the pairs, and the additions to J in global memory, stay double."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-12-25_df64_k"))
sys.dont_write_bytecode = True
import gen_rys_k_df64 as k

k.ARRAYS |= {"gamma_inc", "dm_ij_cache", "Rp_cache", "Rq_cache", "vj_kl_cache", "vj_ij", "vj_cache"}


def quartet(l):
    """A line inside the loop over batch_kl."""
    ind, s = re.match(r"(\s*)(.*)", l).groups()
    s = re.sub(r"\s*//.*", "", s)
    s = re.sub(r"\bgamma_inc\[(\d+)\*256\]", r"gamma_inc[\1]", s)
    fixed = {
        "double fac = PI_FAC;": ["df64 fac = df64(PI_FAC);"],
        "fac = 0.;": ["fac = df64{0.0f, 0.0f};"],
        "if (task_ij == task_kl) fac *= .5;": ["if (task_ij == task_kl) fac = residuum::mul_f(fac, 0.5f);"],
        "else if (task_ij < task_kl) fac = 0.;": ["else if (task_ij < task_kl) fac = df64{0.0f, 0.0f};"],
        "fac = fac / (aij*akl*sqrt(aij+akl));": [
            "const df64 rs = residuum::rsqrt(aij + akl), pq = aij * akl;", "fac = fac * rs / pq;"],
        "double theta = aij * akl / (aij + akl);": ["const df64 theta = pq * (rs * rs);"],
        "double omega = jk.omega;": ["const double omega = jk.omega;"],
        "vj_kl0 = 0.;": ["vj_kl0 = df64{0.0f, 0.0f};"],
        "vj_kl0 += __shfl_down_sync(mask, vj_kl0, offset);": ["vj_kl0 = vj_kl0 + mddf::shfl_down(mask, vj_kl0, offset);"],
        "double *dm = jk.dm + kl_loc0;": ["const double *dm = jk.dm + kl_loc0;"],
    }
    if s in fixed:
        return [ind + x for x in fixed[s]]
    if m := re.fullmatch(r"boys_fn\(gamma_inc, theta, rr, omega, fac, (\d), 0, 256\);", s):
        return [ind + "df64 gamma_inc[%d];" % (int(m[1]) + 1), ind + "mddf::boys_fn<%s>(gamma_inc, theta, rr, omega, fac);" % m[1]]
    if m := re.fullmatch(r"if \(tx == 0\) \{ (vj_kl_cache\[.*?\]) \+= vj_kl0; \}", s):
        return [ind + "if (tx == 0) { %s = %s + vj_kl0; }" % (m[1], m[1])]
    if m := re.fullmatch(r"dm_kl0 = (dm\[\d+\]);", s):
        return [ind + "dm_kl0 = df64(%s);" % m[1]]
    if not s or s[0] in "{}" or re.match(r"(int|for|if|else|break|continue|__syncthreads)\b|qd_kl_max\[", s):
        return [ind + s]
    if m := re.fullmatch(r"double (\w+) = (.*);", s):
        return [ind + "df64 %s = %s;" % (m[1], k.expr(m[2]))]
    if m := re.fullmatch(r"(vj_kl0|vj_ij\[\d+\]) ([+-])= (.*);", s):
        return [ind + "%s = %s;" % (m[1], k.expr(m[3] if m[2] == "+" else "-(%s)" % m[3], m[1]))]
    raise ValueError("unknown statement: " + l)


def kernel(text):
    name = re.match(r"void (md_j_\d_\d)", text)[1]

    def sub(a, b, s, n=1):
        s, c = re.subn(a, b, s, flags=re.M)
        assert c == n, (name, a, c)
        return s

    a = text.index("        for (int batch_kl = 0; batch_kl < ")
    b = text.index("        {\n        double *vj_cache = Rp_cache;")
    head, body, tail = text[:a], text[a:b], text[b:]
    head = sub(r"KERNEL_SETUP\(\);", "KERNEL_SETUP();\n    using residuum::df64;\n"
               "    df64 *vj_kl_cache = reinterpret_cast<df64 *>(vj_kl_shared);", head)
    head = re.sub(r"double \*(Rq_cache|Rp_cache|dm_ij_cache) =", r"df64 *\1 =", head)
    head = sub(r"^    double \*gamma_inc = .*\n", "", head)
    head = sub(r"double vj_kl0, dm_kl0;", "df64 vj_kl0, dm_kl0;", head)
    head = sub(r"vj_kl_cache\[n\] = 0\.;", "vj_kl_cache[n] = df64{0.0f, 0.0f};", head)
    head = sub(r"(R[pq]_cache\[.*?\]) = ([xyz]ij|[xyz]kl|aij|akl);", r"\1 = df64(\2);", head, 8)
    head = sub(r"(R[pq]_cache\[.*?\]) = 2e5;", r"\1 = df64{2e5f, 0.0f};", head, 6)
    head = sub(r"(R[pq]_cache\[.*?\]) = 1\.;", r"\1 = df64{1.0f, 0.0f};", head, 2)
    head = sub(r"(dm_ij_cache\[n\*16\]) = dm\[n\];", r"\1 = df64(dm[n]);", head)
    head = sub(r"double vj_ij\[", "df64 vj_ij[", head)
    head = sub(r"vj_ij\[ij\] = 0;", "vj_ij[ij] = df64{0.0f, 0.0f};", head)
    out = []
    for l in body.rstrip().split("\n"):
        out += quartet(l)
    tail = sub(r"double \*vj_cache = Rp_cache;", "df64 *vj_cache = Rp_cache;", tail)
    tail = sub(r"vj_cache\[thread_id\] \+= (vj_cache\[.*?\]);", r"vj_cache[thread_id] = vj_cache[thread_id] + \1;", tail)
    tail = sub(r"(atomicAdd\(vj\+ij_loc0\+n, vj_cache\[thread_id\])\);", r"\1.to_double());", tail)
    tail = sub(r"(atomicAdd\(vj\+kl_loc0\+kl, vj_kl_cache\[.*\])\);", r"\1.to_double());", tail)
    return head + "\n".join(out) + "\n" + tail


HELPER = '''#include "boys_df64.cuh"
namespace mddf {
__device__ __forceinline__ df64 shfl_down(unsigned int mask, df64 x, int offset) {
    return df64{__shfl_down_sync(mask, x.hi, offset), __shfl_down_sync(mask, x.lo, offset)};
}
}
'''
if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    parts = re.split(r"(?=^void md_j_\d_\d\()", src, flags=re.M)
    assert len(parts) == 13
    text = parts[0]
    for p in parts[1:]:
        e = p.index("\n}\n") + 3
        text += kernel(p[:e]) + p[e:]
    for a, b in (('#include "gvhf-md/boys.cu"\n', HELPER), ("extern __shared__ double vj_kl_cache[];", "extern __shared__ double vj_kl_shared[];")):
        assert text.count(a) == 1
        text = text.replace(a, b)
    if len(sys.argv) > 2:  # register limit in place of upstream's 128, or none
        text = text.replace("__maxnreg__(128)", "__maxnreg__(%s)" % sys.argv[2] if sys.argv[2] != "none" else "")
    sys.stdout.write("// Generated by gen_md_j_df64.py from gpu4pyscf's unrolled_md_j.cu. Do not edit.\n" + text)
