#!/usr/bin/env python3
"""gen_ejk_ip1_df64.py unrolled_ejk_ip1.cu CLASS... > unrolled_ejk_ip1_df64.cu

Rewrites the unrolled gradient kernels of gpu4pyscf v1.8.1 like ../2026-12-25_df64_k/gen_rys_k_df64.py
does the K kernels: the loop over quartets is residuum::df64, with the products of density matrix
elements and the gradient of the pair. The pair data and the additions to global memory stay double.

Only the classes named, as 1000, keep an unrolled kernel. The others go to the general kernel of
gen_ejk_ip1_general_df64.py, which is faster for all but the simplest: unrolled they need too many
registers."""
import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-12-25_df64_k"))
sys.dont_write_bytecode = True
import gen_rys_k_df64 as g

CONST = {}  # variables that hold a constant at this point, as Ix = 1
plain = g.factors


def factors(e):
    if isinstance(e, ast.Name) and e.id in CONST:
        return CONST[e.id], []
    if isinstance(e, ast.Subscript) and e.value.id in ("dm", "dmb"):
        return 1.0, ["df64(%s)" % ast.unparse(e)]
    if isinstance(e, ast.Attribute):
        return 1.0, ["df64(%s)" % ast.unparse(e)]
    return plain(e)


g.factors = factors
g.ARRAYS |= {"dd_cache"}  # in global memory, as large as a double


def constant(rhs):
    t = g.terms(ast.parse(re.sub(r"(?<![\w.])\.5", "0.5", rhs.strip()), mode="eval").body)
    return sum(c for c, _ in t) if all(not f for _, f in t) else None


def statement(l):
    ind, s = re.match(r"(\s*)(.*)", l).groups()
    s = re.sub(r"\s*//.*", "", s)
    if m := re.fullmatch(r"(if \(.*\)) fac_sym \*= .5;", s):
        return [ind + m[1] + " fac_sym = residuum::mul_f(fac_sym, 0.5f);"]
    if m := re.fullmatch(r"double (\w+(, \w+)*);", s):
        return [ind + "df64 %s;" % m[1]]
    if m := re.fullmatch(r"double \*(dmb|ejk|dm) = (.*);", s):
        return [ind + s]
    if m := re.fullmatch(r"(atomicAdd\(ejk\+.*), (v_\w+)\);", s):
        return [ind + "%s, %s.to_double());" % m.groups()]
    s = re.sub(r"\brjri\[", "rjrif[", s)
    if m := re.fullmatch(r"(double )?(\w+) = (.*);", s):
        t = None if re.search(r"[\[/]|\w\(", m[3]) else m[3]
        c = constant(t) if t and (m[1] or m[2] in ("Ix", "Iy", "Iz")) else None
        CONST.pop(m[2], None)
        if c is not None:
            if re.match(r"I[xyz]$|[th]rr_", m[2]):  # never changed afterwards, or only by an assignment
                CONST[m[2]] = c
            return [ind + "%s%s = %s;" % ("df64 " if m[1] else "", m[2], g.const(c))]
    if m := re.fullmatch(r"(\w+) ([+-])= (.*);", s):
        assert m[1] not in CONST, l
        return [ind + "%s = %s;" % (m[1], g.expr(m[3] if m[2] == "+" else "-(%s)" % m[3], m[1]))]
    return g.statement(ind + s)


def sub(p, r, s, n=1):
    s, c = re.subn(p, r, s, flags=re.M)
    assert c == n, (p, c)
    return s


def kernel(k):
    name = re.match(r"void rys_ejk_ip1_(\d{4})", k)
    task = k.index("    for (int task_id = sq_id; task_id < ntasks+sq_id;")
    head, body = k[:task], k[task:k.index("\n}\n")]
    rest = k[k.index("\n}\n"):]
    head = sub(r"(JKENERGY_KERNEL_SETUP\(\);)", r"\1\n    using residuum::df64;\n    constexpr int NR = %d;"
               r"\n    constexpr bool ROOT = true;\n    __shared__ df64 rjrif[3];" % ((sum(map(int, name[1])) + 1) // 2 + 1), head)
    head = re.sub(r"double \*(rw|rlrk|Rpq|gx|cicj_cache) = shared_memory \+",
                  r"df64 *\1 = reinterpret_cast<df64 *>(shared_memory) +", head)
    head = re.sub(r"double \*dd_cache = dd_pool \+", "df64 *dd_cache = reinterpret_cast<df64 *>(dd_pool) +", head)
    head = sub(r"^(\s*)(rjri\[(\w+)\] = .*;)$", r"\1\2\n\1rjrif[\3] = df64(rjri[\3]);", head)
    head = sub(r"cicj_cache\[ij\] = (.*);", r"cicj_cache[ij] = df64(\1);", head)
    head = sub(r"double (v_[ij][xyz]) = 0;", r"df64 \1{0.0f, 0.0f};", head, 6)
    body = re.sub(r"\+\n\s+", "+ ", body)
    out = []
    CONST.clear()
    for l in body.split("\n"):
        out += [l] if l.startswith("    for (int task_id") else statement(l)
        if "int rl = bas[lsh*BAS_SLOTS+PTR_BAS_COORD];" in l:
            out.append("        const df64 rik0(ri[0] - env[rk+0]), rik1(ri[1] - env[rk+1]), rik2(ri[2] - env[rk+2]);")
            out.append("        const df64 xjxi = rjrif[0], yjyi = rjrif[1], zjzi = rjrif[2];")
    return head + "\n".join(out) + rest


if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    parts = re.split(r"(?=^void rys_ejk_ip1_\d{4}\()", src, flags=re.M)
    assert len(parts) == 19
    keep = sys.argv[2:]
    names = [re.match(r"void rys_ejk_ip1_(\d{4})", p)[1] for p in parts[1:]]
    assert set(keep) <= set(names)
    text = parts[0]
    for n, p in zip(names, parts[1:]):
        # the dispatcher still names the others; the first brace in column 0 closes their while (1)
        text += kernel(p) if n in keep else p[:p.index("\n{\n")] + "\n{" + p[p.index("\n}\n") + 2:]
    d = "    int ll = bounds->ll;\n"
    i = text.index(d, text.index("int rys_ejk_ip1_unrolled(")) + len(d)
    text = (text[:i] + "    switch (li*1000 + lj*100 + lk*10 + ll) {\n    case " +
            ": case ".join(n.lstrip("0") or "0" for n in keep) + ": break;\n    default: return 0;\n    }\n" + text[i:])
    # The kernels have 256 threads built in, but upstream launches 512 if one needs no more than 128
    # registers. Its own never do; rys_ejk_ip1_0000 in df64 does.
    text, n = re.subn(r"^ *adjust_threads\(rys_ejk_ip1_\d{4}, nsq_per_block\);\n", "", text, flags=re.M)
    assert n == 9
    a = '#include "gvhf-rys/rys_roots_for_k.cu"\n'
    assert text.count(a) == 1, text[:1500]
    sys.stdout.write("// Generated by gen_ejk_ip1_df64.py from gpu4pyscf's unrolled_ejk_ip1.cu. Do not edit.\n" +
                     text.replace(a, '#include "rys_roots_df64.cuh"\n'))
