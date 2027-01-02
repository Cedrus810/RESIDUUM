#!/usr/bin/env python3
"""gen_ejk_ip1_general_df64.py DIR > rys_contract_jk_ip1_df64.cu, DIR being gpu4pyscf/lib/gvhf-rys

Rewrites rys_ejk_ip1_kernel, for the angular momenta without an unrolled gradient kernel. The rest of
rys_contract_jk_ip1.cu is unchanged."""
import re
import sys

import gen_ejk_ip1_df64 as u

g = u.g
g.ARRAYS |= {"aij_cache"}
g.RECIPROCAL += [("ak * al / akl", "ak * al * inv_akl")]

# The innermost loop. The derivative on l follows from translational invariance.
INNER = "\n".join(
    ["                        const df64 Ix = gx[addrx], Iy = gx[addry], Iz = gx[addrz];",
     "                        const df64 prod_xy = Ix * Iy * dd, prod_xz = Ix * Iz * dd, prod_yz = Iy * Iz * dd;"] +
    ["""                        const df64 gi{x} = gx[addr{x}+i_1];
                        df64 fi{x} = ai2 * gi{x}; if (i{x} > 0) {{ fi{x} = residuum::fma(gx[addr{x}-i_1], df64{{float(-i{x}), 0.0f}}, fi{x}); }}
                        df64 fk{x} = ak2 * gx[addr{x}+k_1]; if (k{x} > 0) {{ fk{x} = residuum::fma(gx[addr{x}-k_1], df64{{float(-k{x}), 0.0f}}, fk{x}); }}
                        df64 fj{x} = aj2 * residuum::fma(-rjrif[{n}], I{x}, gi{x}); if (j{x} > 0) {{ fj{x} = residuum::fma(gx[addr{x}-j_1], df64{{float(-j{x}), 0.0f}}, fj{x}); }}
                        const df64 fl{x} = -(fi{x} + fj{x} + fk{x});
                        v_i{x} = residuum::fma(fi{x}, {p}, v_i{x}); v_j{x} = residuum::fma(fj{x}, {p}, v_j{x});
                        v_k{x} = residuum::fma(fk{x}, {p}, v_k{x}); v_l{x} = residuum::fma(fl{x}, {p}, v_l{x});""".format(x=x, n=n, p=p)
     for n, (x, p) in enumerate((("x", "prod_yz"), ("y", "prod_xz"), ("z", "prod_xy")))])


def statement(l):
    ind, s = re.match(r"(\s*)(.*)", l).groups()
    s = re.sub(r"\s*//.*", "", s)
    if s == "@INNER@":
        return [INNER]
    if s.startswith("rys_roots_for_k("):
        return [ind + "const int NR = jk.omega == 0 || jk.sr_factor == 0 ? nroots : nroots / 2;",
                ind + "rysdf::rys_roots_for_k(NR, true, theta, rr, rw, jk.omega, jk.lr_factor, jk.sr_factor);"]
    if s == "double *reduce = shared_memory + t_id;":
        return [ind + "df64 *reduce = reinterpret_cast<df64 *>(shared_memory) + t_id;"]
    if m := re.fullmatch(r"(reduce\[.*?\]) \+= (reduce\[.*\]);", s):
        return [ind + "%s = %s + %s;" % (m[1], m[1], m[2])]
    if m := re.fullmatch(r"(atomicAdd\(ejk\+.*), (reduce\[.*?\])\);", s):
        return [ind + "%s, %s.to_double());" % m.groups()]
    if s == "dd *= jk.k_factor;":
        return [ind + "dd = dd * df64(jk.k_factor);"]
    if re.match(r"(float div_|reduce\[|int i_1)", s):
        return [ind + s]
    s = re.sub(r"\b([ik]) ?\* ?(b\d\d)\b", r"imul(\2, \1)", s)
    if m := re.fullmatch(r"(_gx\[.*\]) = (s[12]x.*);", s):
        return [ind + "%s = %s;" % (m[1], g.expr(re.sub(r"\brjri\[", "rjrif[", m[2])))]
    return u.statement(ind + s)


def sub(p, r, s, n=1):
    s, c = re.subn(p, r, s, flags=re.M)
    assert c == n, (p, c)
    return s


src = open(sys.argv[1] + "/rys_contract_jk_ip1.cu").read()
# gpu-host's copy has an earlier attempt under this macro; upstream's code is its #else
src = re.sub(r"#ifdef RESIDUUM_USE_DF64\n(?:(?!#endif|#else).*\n)*(?:#else\n((?:(?!#endif).*\n)*))?#endif\n", lambda m: m[1] or "", src)
assert "RESIDUUM" not in src
macro = open(sys.argv[1] + "/build_rys_gxyz.cuh").read()
macro = macro[macro.index("#define BUILD_4C_GXYZ(lj, ll, active)"):macro.index("#define BUILD_3C_GXYZ")]
macro = "\n".join(" " * 12 + re.sub(r"\s*\\$", "", l) for l in macro.rstrip().split("\n")[1:]) + ";"
macro = sub(r"\bactive\b", "task_id < ntasks", macro, 2)

a = src.index("__global__ static\nvoid rys_ejk_ip1_kernel(")
b = src.index("\n}\n", a) + 3
text = src[a:b]
task = text.index("    for (int task_id = sq_id; task_id < ntasks+sq_id;")
head, body = text[:task], text[task:]
head = sub(r"(\s*)(__shared__ double rjri\[3\];)", r"\1using rysdf::df64;\1\2\1__shared__ df64 rjrif[3];", head)
head = sub(r"__shared__ double aij_cache\[2\];", "__shared__ df64 aij_cache[2];", head)
head = sub(r"double \*dd_cache = dd_pool \+", "residuum::df64 *dd_cache = reinterpret_cast<residuum::df64 *>(dd_pool) +", head)
head = sub(r"double \*(rlrk|Rpq|gx|rw|cicj_cache) = shared_memory \+", r"df64 *\1 = reinterpret_cast<df64 *>(shared_memory) +", head, 5)
head = sub(r"^(\s*)(rjri\[(\w+)\] = .*;)$", r"\1\2\n\1rjrif[\3] = df64(rjri[\3]);", head)
head = sub(r"cicj_cache\[ij\] = (.*);", r"cicj_cache[ij] = df64(\1);", head)
head = sub(r"double (v_[ij][xyz]) = 0;", r"df64 \1{0.0f, 0.0f};", head, 6)
body = sub(r" *BUILD_4C_GXYZ\(lj, ll, task_id < ntasks\);", lambda m: macro, body)
i = body.index("                        double Ix = gx[addrx];")
j = body.index("v_lz += flz * prod_xy;") + len("v_lz += flz * prod_xy;")
body = body[:i] + "@INNER@" + body[j:]
out = []
u.CONST.clear()
for l in body.split("\n"):
    out += [l] if l.startswith("    for (int task_id") else statement(l)
    if "int rl = bas[lsh*BAS_SLOTS+PTR_BAS_COORD];" in l:
        out.append("        const df64 rik0(ri[0] - env[rk+0]), rik1(ri[1] - env[rk+1]), rik2(ri[2] - env[rk+2]);")
k = src.index('#include "build_rys_gxyz.cuh"\n')
sys.stdout.write("// Generated by gen_ejk_ip1_general_df64.py from gpu4pyscf's rys_contract_jk_ip1.cu. Do not edit.\n" +
                 src[:k] + '#include "rys_roots_df64.cuh"\n' + src[k:a] + head + "\n".join(out) + src[b:])
