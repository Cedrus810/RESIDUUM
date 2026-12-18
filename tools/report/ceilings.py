"""C2: reproduce the accepted C0 inputs and compute conditional arithmetic ceilings."""
from report_body import render
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/generate_basis'))
import generate_basis as basis

DAY = ROOT/'experiments'
C0 = DAY/'2026-12-16_c0_fulda'
B1 = DAY/'2026-12-16_c0_mem_rerun'
OUT = DAY/'2026-12-16_ceilings'
KS = (64,256,1024,4096,16384,65536)


def read(directory):
    if 'END passed' not in (directory/'run.log').read_text().splitlines()[-1]:
        raise ValueError(directory)
    with (directory/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    index = {(r['mode'],r['variant']):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError('duplicate results')
    return index


def audit():
    data = read(C0)
    corrected = read(B1)
    if len(data)!=35 or set(corrected)!={(f'mem_{m}','base') for m in ('read','write','copy')}:
        raise ValueError('incomplete run')
    data.update(corrected)
    for key,row in data.items():
        name,variant=key
        if row['status']=='unavailable' and name=='mma_int4':
            continue
        directory=B1 if key in corrected else C0
        events=[e for e in map(json.loads,(directory/f'{name}_{variant}.jsonl').read_text().splitlines())
                if e[0]=='event']
        samples=[e for e in events if e[2]==0][-20:]
        if len(samples)!=20 or not all(e[3]==int(row['loops']) for e in samples):
            raise ValueError(key)
        rates=[]
        for _,_,_,a,b,_,(ms,blocks,secondary,words,_) in samples:
            if key in corrected:
                if words!=402653184 or blocks!=680:
                    raise ValueError('unexpected B1 geometry')
                rate=words*4*a*(2 if name=='mem_copy' else 1)/(ms*1e6)
            else:
                factor=32*int(row['shape'].split('k')[-1]) if name.startswith('mma_') else (
                    2 if name=='fp32_fma_dep' else 16)
                rate=blocks*256*a*factor/(ms*1e9)
            rates.append(rate)
        q=statistics.quantiles(rates,n=10,method='inclusive')
        for field,value in [('median',statistics.median(rates)),('p10',q[0]),('p90',q[8])]:
            if not math.isclose(value,float(row[field]),rel_tol=1e-10):
                raise ValueError((key,field,value))
        if row['overlap']:
            x,y=[statistics.median([e[-1][0] for e in events if e[2]==p][-7:]) for p in (1,2)]
            eta=(x+y-statistics.median(e[-1][0] for e in samples))/min(x,y)
            if not math.isclose(eta,float(row['overlap'])):
                raise ValueError((name,'overlap'))
    return data


def products():
    tables={}
    for s in range(2,25):
        table=basis.build(s)
        basis.verify(table)
        saved=json.loads((ROOT/f'src/arithmetic/rns/generated/basis_s{s:02}.json').read_text())
        if saved!=table:
            raise ValueError(s)
        tables[s]=int(table['P_hex'],16)
    return tables


def channels(tables,k,q):
    # Same budget as L3, including |X|=2^q on rounding carry.
    return next(s for s,p in tables.items() if p>2*k*(1<<(2*q)))


def slice_cost(k,q,width,cap,atom,merge):
    options=[]
    for beta in range(1,cap+1):
        # Longest aligned chunk for each width minimizes the number of merges.
        kc=min(k,(1<<width)//(1<<(2*beta)))//atom*atom
        if not kc:
            continue
        d=(q+beta-1)//beta
        n=d*(d+1)//2*(1+merge*math.ceil(k/kc)/k)
        options.append((n,-kc,-beta,d))
    n,kc,beta,d=min(options)
    return n,-kc,-beta,d


def scenarios(data,tables,k,q,merge):
    def emit(name,unit,cost,adr,contract,**details):
        key=(unit,'random' if unit.startswith('mma_') else 'base')
        measured=data[key]
        if measured['status']!='ok' or measured['c2']!='1':
            raise ValueError(key)
        speed=float(measured['median'])/cost
        native=float(data['fp64_fma','base']['median'])
        return dict(K=k,q=q,f=merge,node=name,unit=unit,rate=float(measured['median']),
                    cost=cost,ceiling=speed,ratio=speed/native,
                    decision='baseline' if name=='Native' else 'retain' if speed>native else 'drop',
                    adr=adr,contract=contract,**details)
    yield emit('Native','fp64_fma',1,'-','vendor')
    s=channels(tables,k,q)
    yield emit('ModularInt8','mma_int8',s,'L1-L10','conditional exact',channels=s)
    # 24-bit coprime odd moduli (design_v0.2 §4.2); signed 64-bit sum gives large kc,
    # and end-of-chunk reduction uses the same SIMT overhead model as Slice*.
    mods=[]
    p=(1<<24)-1
    while math.prod(mods)<=2*k*2**(2*q):
        if math.gcd(p,math.prod(mods))==1:
            mods.append(p)
        p-=2
    rmax=max(mods)//2
    kc=min(k,((1<<63)-1)//(rmax*rmax))
    imad_cost=len(mods)*(1+merge*math.ceil(k/kc)/k)
    yield emit('ModularImad','imad_wide',imad_cost,'0009','conditional exact',
               channels=len(mods),kc=kc,moduli=' '.join(map(str,mods)))
    for name,unit,width,cap,atom in [
        ('SliceInt8','mma_int8',31,7,32),('SliceF16','mma_f16_f32acc',24,11,16),
        ('SliceBf16','mma_bf16_f32acc',24,8,16),('SliceTf32','mma_tf32',24,11,8),
        ('SliceMX8','mma_mxfp8',24,4,32),('SliceE4','mma_fp8',24,4,32),
        ('SliceE5','mma_e5m2',24,3,32),('SliceF32Simt','fp32_fma',24,12,1),
        ('SliceImad','imad_lo',31,15,1),('SliceWide','imad_wide',63,31,1)]:
        n,kc,beta,d=slice_cost(k,q,width,cap,atom,merge if atom==1 else 0)
        yield emit(name,unit,n,'0010','truncation bound required',kc=kc,beta=beta,d=d)


def main():
    data=audit()
    tables=products()
    OUT.mkdir(exist_ok=True)
    grid=[]
    for q in (56,54,53):
        for f in (8,4,16):
            for k in KS:
                grid.extend(sorted(scenarios(data,tables,k,q,f),key=lambda r:-r['ceiling']))
    with (OUT/'ceilings.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=list(grid[0])+['kc','beta','d','moduli'])
        writer.writeheader()
        writer.writerows(grid)
    (OUT/'report.md').write_text(render(data,grid,KS))
    primary=[r for r in grid if r['q']==56 and r['f']==8]
    print('C0 verified. Scenarios:',len(grid))
    for k in KS:
        print(k,' '.join(f"{r['node']}={r['ceiling']:.2f}" for r in primary if r['K']==k))


if __name__=='__main__':
    main()
