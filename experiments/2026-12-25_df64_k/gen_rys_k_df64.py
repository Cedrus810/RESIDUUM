#!/usr/bin/env python3
"""gen_rys_k_df64.py unrolled_rys_k.cu > unrolled_rys_k_df64.cu

Rewrites the 25 unrolled K kernels of gpu4pyscf v1.8.1: the loops over primitives run in
residuum::df64, and so do the products with the density matrix. The pair data and the additions to K
in global memory stay double. An unknown statement is an error."""
import ast
import re
import sys

ARRAYS = {"rw", "rlrk", "Rpq", "gx", "_gx", "goutf", "rjrif", "cicj_cache"}  # hold df64


def const(x):
    return "df64{%rf, 0.0f}" % float(x)


def factors(e):
    """(constant, [df64 code]) of a product."""
    if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
        a, b = factors(e.left), factors(e.right)
        return a[0] * b[0], a[1] + b[1]
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
        c, f = factors(e.operand)
        return -c, f
    if isinstance(e, ast.Constant):
        return float(e.value), []
    if isinstance(e, ast.Name):
        if e.id == "PI_FAC":
            return 1.0, ["df64(PI_FAC)"]
        return 1.0, [e.id]
    if isinstance(e, ast.Subscript):
        s = ast.unparse(e)
        n = e.value.id
        if n in ARRAYS:
            return 1.0, [s]
        assert n == "env", s
        return 1.0, ["df64(%s)" % s]
    if isinstance(e, ast.Call):
        if e.func.id == "imul":  # by an integer variable
            return 1.0, ["residuum::mul_f(%s, float(%s))" % (e.args[0].id, e.args[1].id)]
        assert e.func.id == "exp"
        return 1.0, ["residuum::exp(%s)" % value(e.args[0])]
    if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)):
        return 1.0, ["(%s)" % value(e)]
    raise ValueError(ast.dump(e))


def scaled(c, f):
    """Absorbs the constant in the first factor: [codes], none if the product is a constant."""
    if c == 1 or not f:
        return f
    return ["(-%s)" % f[0] if c == -1 else "residuum::mul_f(%s, %rf)" % (f[0], c)] + f[1:]


def terms(e, sign=1):
    if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)):
        return terms(e.left, sign) + terms(e.right, sign if isinstance(e.op, ast.Add) else -sign)
    c, f = factors(e)
    return [(c * sign, f)]


def value(e, start=None):
    """start + e, with a fused multiply-add for every product but the first."""
    t = [x for x in terms(e) if x[0] != 0]
    if start is None:
        # begin with a term that is not a product, if there is one
        t.sort(key=lambda x: len(x[1]) > 1)
        c, f = t.pop(0) if t else (0.0, [])
        start = " * ".join(scaled(c, f)) if f else const(c)
    for c, f in t:
        if not f:
            start = "%s + %s" % (start, const(c))
        elif len(f) == 1:
            start = "%s - %s" % (start, f[0]) if c == -1 else "%s + %s" % (start, scaled(c, f)[0])
        else:
            g = scaled(c, f)
            start = "residuum::fma(%s, %s, %s)" % (" * ".join(g[:-1]), g[-1], start)
    return start


def expr(s, start=None):
    return value(ast.parse(re.sub(r"(?<![\w.])\.5", "0.5", s.strip()), mode="eval").body, start)


# Quotients become products with reciprocals formed once per pair of primitives.
RECIPROCAL = [
    ("cicj * ckcl / (aij*akl*sqrt(aij+akl))", "cicj * ckcl * inv_aij * inv_akl * rs"),
    ("cicj / (aij*akl*sqrt(aij+akl))", "cicj * inv_aij * inv_akl * rs"),
    ("aij * akl / (aij + akl)", "aij * akl * inv_s"),
    ("rt / (aij + akl)", "rt * inv_s"),
    (".5/aij", ".5*inv_aij"),
    (".5/akl", ".5*inv_akl"),
]


def statement(l):
    """One line inside the loop over tasks."""
    ind, s = re.match(r"(\s*)(.*)", l).groups()
    s = re.sub(r"\s*//.*", "", s)
    s = re.sub(r"\brjri\[", "rjrif[", s)
    s = re.sub(r"\bgout\[", "goutf[", s).replace("{ goutf[n] = 0; }", "{ goutf[n] = df64{0.0f, 0.0f}; }")
    if not s or s[0] in "#}" or re.match(r"(int|uint32_t|for|if \((?!ksh == lsh|ish\*)|switch|case|break|continue|__syncthreads)\b", s):
        return [ind + s]
    if m := re.fullmatch(r"double goutf\[(\d+)\];", s):
        return [ind + "df64 goutf[%s];" % m[1]]
    if s == "double s0, s1, s2;":
        return [ind + "df64 s0, s1, s2;"]
    if m := re.fullmatch(r"(if \(.*\)) fac_sym \*= .5;", s):
        return [ind + m[1] + " fac_sym = residuum::mul_f(fac_sym, 0.5f);"]
    if m := re.fullmatch(r"double (x|y|z)l\1k = (env\[rl\+\d\] - env\[rk\+\d\]);", s):
        return [ind + "df64 %sl%sk(%s);" % (m[1], m[1], m[2])]  # difference of coordinates in double
    if m := re.fullmatch(r"double \*_gx = (.*);", s):
        return [ind + "df64 *_gx = %s;" % m[1]]
    if s.startswith("rys_roots_for_k(nroots, theta, rr, rw, "):
        return [ind + s.replace("rys_roots_for_k(nroots, ", "rysdf::rys_roots_for_k(NR, ROOT, ")]
    if s == "double aj_aij = aj / aij;":
        return [ind + x for x in ("const df64 inv_aij = df64{1.0f, 0.0f} / aij;", "df64 aj_aij = aj * inv_aij;",
                                  "const df64 rs = residuum::rsqrt(aij + akl), inv_s = rs * rs;")]
    if s == "double al_akl = al / akl;":
        return [ind + "const df64 inv_akl = df64{1.0f, 0.0f} / akl;", ind + "df64 al_akl = al * inv_akl;"]
    for a, b in RECIPROCAL:
        s = s.replace(a, b)
    # The centres enter only as their difference, which is formed in double: rik = ri - rk.
    s = re.sub(r"^(double [xyz]ij = )ri\[\d\] \+ ", r"\1", s)
    s = re.sub(r"^(double [xyz]kl = )env\[rk\+\d\] \+ ", r"\1", s)
    if m := re.fullmatch(r"double (.)pq = \1ij - \1kl;", s):
        return [ind + "df64 {0}pq = (rik{1} + {0}ij) - {0}kl;".format(m[1], "xyz".index(m[1]))]
    if m := re.fullmatch(r"double (\w+) = (.*);", s):
        return [ind + "df64 %s = %s;" % (m[1], expr(m[2]))]
    if m := re.fullmatch(r"([\w\[\]*+ ]+?) (\+?)= (.*);", s):
        return [ind + "%s = %s;" % (m[1], expr(m[3], m[1] if m[2] else None))]
    raise ValueError("unknown statement: " + l)


def contraction(l):
    """One line of the products with the density matrix after the loops over primitives."""
    ind, s = re.match(r"(\s*)(.*)", l).groups()
    if m := re.fullmatch(r"double (dm_\w+) = (dm\[.*\]);", s):
        return ind + "df64 %s(%s);" % (m[1], m[2])
    if m := re.fullmatch(r"double (v\w+) = 0;", s):
        return ind + "df64 %s{0.0f, 0.0f};" % m[1]
    if m := re.fullmatch(r"double (v\w+) = (gout.*);", s):
        return ind + "df64 %s = %s;" % (m[1], expr(re.sub(r"\bgout\[", "goutf[", m[2])))
    if m := re.fullmatch(r"(v\w+) \+= (gout.*);", s):
        return ind + "%s = %s;" % (m[1], expr(re.sub(r"\bgout\[", "goutf[", m[2]), m[1]))
    if m := re.fullmatch(r"atomicAdd\((vk\+.*), (v\w+)\);", s):
        return ind + "atomicAdd(%s, %s.to_double());" % m.groups()
    assert "gout[" not in s and not re.match(r"double [^*]|v\w+ [+]?=|atomicAdd", s), l
    return l


def kernel(k):
    name = re.match(r"void (rys_k_(\d{4}))", k)
    order = sum(map(int, name[2]))

    def sub(a, b, s, n=1):
        s, c = re.subn(a, b, s, flags=re.M)
        assert c == n, (name[1], a, c)
        return s

    task = k.index("    for (int task_id = sq_id; task_id < ntasks+sq_id;")
    end = k.index("        if (task_id < ntasks) {\n            int *ao_loc")
    head, body, tail = k[:task], k[task:end], k[end:]
    head = sub(r"(JKMATRIX_KERNEL_SETUP\(\);)", r"\1\n    using residuum::df64;\n    constexpr int NR = %d;"
               r"\n    constexpr bool ROOT = %s;\n    __shared__ df64 rjrif[3];" % (order // 2 + 1, "true" if order else "false"), head)
    head = re.sub(r"double \*(rw|rlrk|Rpq|gx|cicj_cache) = shared_memory \+",
                  r"df64 *\1 = reinterpret_cast<df64 *>(shared_memory) +", head)
    head = sub(r"^(\s*)(rjri\[(\w+)\] = .*;)$", r"\1\2\n\1rjrif[\3] = df64(rjri[\3]);", head)
    head = sub(r"cicj_cache\[ij\] = (.*);", r"cicj_cache[ij] = df64(\1);", head)
    out = []
    for l in body.rstrip().split("\n"):
        out += [l] if l.startswith("    for (int task_id") else statement(l)
        if "int rl = bas[lsh*BAS_SLOTS+PTR_BAS_COORD];" in l:
            out.append("        const df64 rik0(ri[0] - env[rk+0]), rik1(ri[1] - env[rk+1]), rik2(ri[2] - env[rk+2]);")
    return head + "\n".join(out) + "\n" + "\n".join(map(contraction, tail.split("\n")))


if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    parts = re.split(r"(?=^void rys_k_\d{4}\()", src, flags=re.M)
    assert len(parts) == 26
    last = parts[-1].index("\n}\n") + 3  # the dispatcher follows the last kernel
    text = parts[0] + "".join(kernel(p) for p in parts[1:-1]) + kernel(parts[-1][:last]) + parts[-1][last:]
    a = '#include "gvhf-rys/rys_roots_for_k.cu"\n'
    assert text.count(a) == 1
    sys.stdout.write("// Generated by gen_rys_k_df64.py from gpu4pyscf's unrolled_rys_k.cu. Do not edit.\n" +
                     text.replace(a, '#include "rys_roots_df64.cuh"\n'))
