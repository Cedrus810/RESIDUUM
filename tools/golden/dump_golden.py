"""Export the independent reference results. Run with python3 -B."""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/reference"))
from residuum_ref import binary64 as fp, gen, gemm, quantize, rns


def packing(out, rng):
    cases = [(2**53+1, 0), (2**53+3, 0), (4*(2**53+1)+1, -2),
             (2**54-1, 0), (1, -1074), (1, -1075), (3, -1075), (3, -1076),
             (-1, -1074), (2**53-1, -1075), (1, 1024), (-1, 1024),
             (2**53-1, 971), (2**54-1, 970), (0, 0)]
    cases.extend((x, e) for x in (2**32-1, 2**32, 2**64-1, 2**64, 2**96+1, 2**160-1)
                 for e in (-200, -64, -33, -32, -31, 0, 31))
    for count, width, lo, hi in [(40000, 200, -1300, 1100), (4000, 256, -4400, 2200)]:
        for _ in range(count):
            b = rng.randrange(width)
            x = (1 << b) | rng.getrandbits(b)
            cases.append((rng.choice([-x, x]), rng.randint(lo, hi)))
    with (out/'pack_rne.txt').open('w') as f:
        print('# seed 181, 57 directed, 40000 uniform widths 1..200 e=-1300..1100, 4000 widths 1..256 e=-4400..2200', file=f)
        for x, e in cases:
            n = max(1, (abs(x).bit_length()+31)//32)
            row = [int(x < 0), n, *((abs(x) >> (32*i)) & 0xffffffff for i in range(n)), e, fp.pack_rne(x, e)]
            print(*(format(v, 'x') for v in row), file=f)


def vectors(out, rng):
    cases = [(55, [3., -5., 0., 8.]), (50, [fp.from_bits(x) for x in (1,5,2**63+7)]),
             (1, [0., -0.]), (4, [15.5, 1.]), (127, [1., 2.**-126, -2.**-127])]
    for i in range(428):
        cases.append((rng.randint(2,60) if i < 300 else i-300 or 1,
                      [rng.uniform(-1,1)*2.**rng.randint(-60,60) for _ in range(17)]))
    with (out/'quantize.txt').open('w') as f:
        for q, row in cases:
            bits = list(map(fp.to_bits, row))
            x, a, exact = quantize.quantize_vector(list(map(fp.decode, bits)), q)
            print(q, len(row), a, int(exact), *bits, *x, file=f)


def tables(out, rng, basis):
    with (out/'basis.txt').open('w') as f:
        for s in range(2,25):
            d = json.loads((ROOT/f'src/arithmetic/rns/generated/basis_s{s:02}.json').read_text())
            print(s, d['crt_e_limbs'], int(d['P_hex'],16), *d['moduli'], *d['safe_k'],
                  *(int(w,16) for w in d['weights_hex']), file=f)
    with (out/'residue.txt').open('w') as f:
        for b in range(1,129):
            for sign in (1,-1):
                x = sign*((1 << (b-1)) | rng.getrandbits(b-1))
                print(x, *(rns.centered(x,p) for p in basis.moduli), file=f)
    with (out/'crt_s16.txt').open('w') as f:
        for s in (2,5,12,16,20,24):
            t = rns.Basis(rns.generate_moduli(s))
            edges = [1,t.half,t.half-1,2**32-1,2**32,2**64-1,2**64]
            for z in [0]+[sign*x for x in edges if x<=t.half for sign in (-1,1)]+[rng.randint(-t.half,t.half) for _ in range(3000)]:
                print(s, z, *(z%p for p in t.moduli), file=f)


def matrices():
    rng = np.random.default_rng(10)
    yield 'uniform', gen.uniform(rng,16,64), gen.uniform(rng,64,16)
    for name, fn in [('hpl',gen.hpl_like), ('rowscaled',gen.row_col_scaled), ('sparse',gen.sparse)]:
        yield name, fn(rng,5,32), fn(rng,32,6)
    for phi in (.5,1,2,3,4):
        yield f'phi{phi}', gen.phi(rng,5,32,phi), gen.phi(rng,32,6,phi)
    yield 'cancel', *gen.cancellation(rng,5,32,6)
    yield 'normal', rng.normal(size=(5,32)), rng.normal(size=(32,6))
    a, b = gen.uniform(rng,5,32), gen.uniform(rng,32,6)
    yield 'rankdef', np.outer(a[:,0],a[0]), b
    yield 'subnormal', np.ldexp(a,-1040), b
    yield 'nearoverflow', np.ldexp(a,600), np.ldexp(b,420)
    a[0], b[:,0] = 0., -0.
    yield 'zeros', a, b
    yield 'exact', np.ldexp(rng.integers(-2**20,2**20,(11,50)),-7), np.ldexp(rng.integers(-2**20,2**20,(50,6)),9)


def main(out):
    rng = random.Random(181)
    basis = rns.Basis(rns.generate_moduli(16))
    (out/'gemm_cases').mkdir(parents=True, exist_ok=True)
    packing(out, rng)
    vectors(out, rng)
    tables(out, rng, basis)
    with (out/'gemm_cases/budget.txt').open('w') as f:
        for k in (1,64,1024,16384,2**20):
            print(k, *gemm.plan_bits(basis,k), file=f)
    with (out/'gemm_cases/matrices.txt').open('w') as f:
        for name,a,b in matrices():
            d = gemm.emulated_gemm(a,b,basis)
            print(name, *a.shape, b.shape[1], file=f)
            for x in (a,b):
                print(*(format(int(v),'x') for v in x.view(np.uint64).flatten('F')),file=f)
            for key in ('a','b','exact_a','exact_b','X','Y','Z','bits'):
                print(*map(int,np.asarray(d[key]).flatten('F')),file=f)
            for p in basis.moduli:
                print(*map(int,(d['Z']%p).flatten('F')),file=f)
            print(*map(int,gemm.exact_gemm_bits(a,b).flatten('F')),file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'tests/integer_oracle/golden')
    main(parser.parse_args().out)
