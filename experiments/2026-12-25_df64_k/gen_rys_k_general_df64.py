#!/usr/bin/env python3
"""gen_rys_k_general_df64.py rys_contract_k.cu > rys_contract_k_df64.cu

Rewrites rys_k_kernel, for the angular momenta without an unrolled kernel, like gen_rys_k_df64.py
does the unrolled ones. The rest of the file is unchanged."""
import re
import sys

sys.dont_write_bytecode = True
import gen_rys_k_df64 as g

g.RECIPROCAL += [("ak * al / akl", "ak * al * inv_akl")]
HELPERS = '''
namespace rysdf {
template <int I, int J, int K, int L>
__device__ __forceinline__
void inner_dot(df64 *gout, df64 *g, int *addr_i, int *addr_j, int *addr_k, int *addr_l)
{
#pragma unroll
    for (int l = 0; l < L; ++l) {
#pragma unroll
    for (int k = 0; k < K; ++k) {
        int kx = addr_k[k*3+0] + addr_l[l*3+0];
        int ky = addr_k[k*3+1] + addr_l[l*3+1];
        int kz = addr_k[k*3+2] + addr_l[l*3+2];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        int jx = addr_j[j*3+0] + kx;
        int jy = addr_j[j*3+1] + ky;
        int jz = addr_j[j*3+2] + kz;
#pragma unroll
    for (int i = 0; i < I; ++i) {
        int n = i + j * 3 + k * 9 + l * 27;
        gout[n] = residuum::fma(g[addr_i[i*3+0] + jx] * g[addr_i[i*3+1] + jy], g[addr_i[i*3+2] + jz], gout[n]);
    } } } }
}

__device__ __forceinline__
void load_dm(double *dm, df64 *dm_cache, int nao, int i0, int j0, int ioff, int joff, int nfi, int nfj)
{
    int di = nfi - ioff;
    int dj = nfj - joff;
    double *dm_local = dm + (i0+ioff)*(size_t)nao+j0+joff;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        dm_cache[i*3+j] = i < di && j < dj ? df64(dm_local[i*nao+j]) : df64{0.0f, 0.0f};
    } }
}

template <int I, int J, int K, int L>
__device__ __forceinline__
void dot_dm(double *vk, df64 *dm_cache, df64 *gout, int nao, int i0, int l0, int ioff, int loff, int nfi, int nfl)
{
    int dl = nfl - loff;
    int di = nfi - ioff;
    double *vk_local = vk + (i0+ioff)*(size_t)nao+l0+loff;
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        if (l >= dl) break;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (i >= di) break;
        df64 v{0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            v = residuum::fma(gout[i * I + j * J + k * K + l * L], dm_cache[j*3+k], v);
        } }
        atomicAdd(vk_local+i*nao+l, v.to_double());
    } }
}
} // namespace rysdf
'''


def statement(l):
    ind, s = re.match(r"(\s*)(.*)", l).groups()
    s = re.sub(r"\s*//.*", "", s)
    if m := re.fullmatch(r"(if \(.*\)) fac_sym \*= .5;", s):
        return [ind + m[1] + " fac_sym = residuum::mul_f(fac_sym, 0.5f);"]
    if s == "double gout[GOUT_WIDTH1];":
        return [ind + "df64 goutf[GOUT_WIDTH1];"]
    if s == "double s0x, s1x, s2x;":
        return [ind + "df64 s0x, s1x, s2x;"]
    if m := re.fullmatch(r"(case \d+ ?: )inner_dot(<.*>\()gout(, gx, .*)", s):
        return [ind + m[1] + "rysdf::inner_dot" + m[2] + "goutf" + m[3]]
    if s.startswith("rys_roots_for_k("):
        return [ind + "const int NR = kmat.omega == 0 || kmat.sr_factor == 0 ? nroots : nroots / 2;",
                ind + "rysdf::rys_roots_for_k(NR, true, theta, rr, rw, kmat.omega, kmat.lr_factor, kmat.sr_factor);"]
    if re.match(r"(GXYZOffset|int \*)", s):
        return [ind + s]
    s = re.sub(r"\b([ik]) ?\* ?(b\d\d)\b", r"imul(\2, \1)", s)
    if m := re.fullmatch(r"(_gx\[.*?\]) = (s[12]x.*);", s):
        return [ind + "%s = %s;" % (m[1], g.expr(m[2]))]
    return g.statement(ind + s)


def sub(p, r, s, n=1):
    s, c = re.subn(p, r, s, flags=re.M)
    assert c == n, (p, c)
    return s


src = open(sys.argv[1]).read()
a = src.index("// gout_pattern = ((li == 0) << 3)")
b = src.index("\n}\n", a) + 3
text = src[a:b]
x = text.index("    for (int task_id = sq_id; task_id < ntasks+sq_id;")
y = text.index("        __syncthreads();\n\n        if (task_id < ntasks) {\n            GXYZOffset goff")
head, body, tail = text[:x], text[x:y], text[y:]
head = sub(r"(\s*)(__shared__ double rjri\[3\];)", r"\1using rysdf::df64;\1\2\1__shared__ df64 rjrif[3];", head)
head = sub(r"__shared__ double aij_cache\[2\];", "__shared__ df64 aij_cache[2];", head)
head = sub(r"double \*(rlrk|Rpq|gx|rw|cicj_cache) = shared_memory \+", r"df64 *\1 = reinterpret_cast<df64 *>(shared_memory) +", head, 5)
head = sub(r"^(\s*)(rjri\[(\w+)\] = .*;)$", r"\1\2\n\1rjrif[\3] = df64(rjri[\3]);", head)
head = sub(r"cicj_cache\[ij\] = (.*);", r"cicj_cache[ij] = df64(\1);", head)
g.ARRAYS |= {"aij_cache"}
body = sub(r"(rys_roots_for_k\(.*,)\n\s*(.*\);)", r"\1 \2", body)
out = []
for l in body.rstrip().split("\n"):
    out += [l] if l.startswith("    for (int task_id") else statement(l)
    if "int rl = bas[lsh*BAS_SLOTS+PTR_BAS_COORD];" in l:
        out.append("        const df64 rik0(ri[0] - env[rk+0]), rik1(ri[1] - env[rk+1]), rik2(ri[2] - env[rk+2]);")
tail = sub(r"double dm_cache\[9\];", "df64 dm_cache[9];", tail)
tail = sub(r"\bload_dm\(", "rysdf::load_dm(", tail, 4)
tail = sub(r"\bdot_dm(<.*>)\(vk, dm_cache, gout,", r"rysdf::dot_dm\1(vk, dm_cache, goutf,", tail, 4)
assert src.count('#include "rys_contract_k.cuh"\n') == 1
sys.stdout.write("// Generated by gen_rys_k_general_df64.py from gpu4pyscf's rys_contract_k.cu. Do not edit.\n" +
                 src[:a].replace('#include "rys_contract_k.cuh"\n', '#include "rys_contract_k.cuh"\n#include "rys_roots_df64.cuh"\n' + HELPERS) +
                 head + "\n".join(out) + "\n" + tail + src[b:])
