"""C1 supplement: every active MMA has all K products nonzero."""
import csv
import json
import random
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

from tc_cases import FORMATS, operand, output
from verify_tc import dot

LIMIT = 1 << 24
TARGETS = ('f16','bf16','tf32','e4m3','e5m2','mx8')
SAMPLES = 4096


def alphabet(name, bits):
    # Integer subset exactly encodable in the carrier. E4M3 max finite is 448.
    _, f, _, _ = FORMATS[name]
    cap = min((1 << bits)-1,448 if name in ('e4m3','mx8') else 65504)
    return [x for x in range(1,cap+1) if x % (1 << max(0,x.bit_length()-1-f)) == 0]


def vectors(name, n, rng):
    k = 256 // FORMATS[name][0]
    width = 24 - (n*k).bit_length()+1
    for ax,by in sorted({(width//2,width//2),(width//2,width-width//2),
                         (width-width//2,width//2)}):
        xs,ys = alphabet(name,ax),alphabet(name,by)
        mx,my = xs[-1],ys[-1]
        length = n*k
        for i in range(SAMPLES):
            # Sample magnitudes over the full representable integer alphabet.
            pairs=[(rng.choice(xs)*rng.choice((-1,1)),rng.choice(ys)*rng.choice((-1,1)))
                   for _ in range(length)]
            # MXFP8 uses a distinct effective scale in the second MMA.
            if name=='mx8' and n==2 and i%2:
                pairs[k:]=[(x, y) if x%2==0 else (2,y) for x,y in pairs[k:]]
            yield ax,by,'random',i,pairs,0
        full=[(mx,my)]*length
        alt=[(mx if i%2 else -mx,my) for i in range(length)]
        grad=[(xs[(len(xs)-1)*i//(length-1)],ys[(len(ys)-1)*i//(length-1)])
              for i in range(length)]
        spare=LIMIT-length*mx*my
        for idx,(label,pairs,init) in enumerate([
            ('max',full,0),('negative',[(-mx,my)]*length,0),
            ('alternating',alt,0),('gradient',grad,0),('reverse',grad[::-1],0),
            ('initial',alt,-spare),('boundary',full,spare),
            ('boundary_cancel',alt,spare),('outside',full,spare+1),
            ('outside_cancel',alt,spare+1)]):
            yield ax,by,label,idx,pairs,init


def build():
    rng=random.Random(181)
    data=bytearray()
    meta=[]
    for name in FORMATS:
        # The original probe reads a nonempty batch per format. Controls are
        # excluded from all dense statistics and verified separately.
        if name not in TARGETS:
            data.extend(struct.pack('<I37I',1,*([0]*37)))
            meta.append(None)
            continue
        offset=len(data)
        data.extend(bytes(4))
        start=len(meta)
        k=256//FORMATS[name][0]
        for n in (1,2):
            for a,b,label,i,pairs,init in vectors(name,n,rng):
                words=[]
                exact=init
                budget=abs(init)
                refs=[]
                for j in range(2):
                    block=pairs[k*j:k*(j+1)]
                    scale=-1 if name=='mx8' and j==1 and label=='random' and i%2 else 0
                    terms=[(h,x,y) for h,(x,y) in enumerate(block)]
                    raw,_=operand(name,terms,(scale,scale))
                    words.extend(raw)
                    products=[(x*y)//(1<<-scale) for x,y in block]
                    exact+=sum(products)
                    budget+=sum(map(abs,products))
                    refs.append(output(name,exact))
                if label.startswith('outside'):
                    assert budget==LIMIT+1
                else:
                    assert budget<=LIMIT
                meta.append((name,n,a,b,label,i,init,budget,exact,*refs))
                data.extend(struct.pack('<37I',*words,output(name,init)))
        struct.pack_into('<I',data,offset,len(meta)-start)
    return data,meta


def verify(out,data,meta,dest):
    raw=(out/'answers.bin').read_bytes()
    assert len(raw)==12*len(meta)
    counts=Counter()
    groups=Counter()
    pos=0
    with (dest/'dense.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('format N beta_A beta_B family index init abs_sum exact ref1 ref2 gpu1 gpu2 bad_mask'.split())
        for row,(a,b,mask) in zip(meta,struct.iter_unpack('<III',raw),strict=True):
            if not pos or not left:
                left=struct.unpack_from('<I',data,pos)[0]
                pos+=4
            regs=struct.unpack_from('<37I',data,pos)
            pos+=148
            left-=1
            if row is None:
                assert not (a or b or mask)
                continue
            name,n,ax,by,label,i,init,budget,exact,first,last=row
            # Independent decode of the actual GPU input bytes.
            value=struct.unpack('<f',struct.pack('<I',regs[-1]))[0]
            assert value==init
            value+=dot(name,regs[:18])
            assert output(name,value)==first
            value+=dot(name,regs[18:36])
            assert value==exact and output(name,value)==last
            w.writerow([*row,a,b,mask])
            domain='inside' if budget<=LIMIT else 'outside'
            groups[f'{name}/{n}/{ax}/{by}/{label}']+=1
            counts[domain]+=1
            if mask or a!=first or b!=last:
                counts[domain+'_rne_mismatch']+=1
            if domain=='outside' and struct.unpack('<f',struct.pack('<I',b))[0]!=exact:
                counts['outside_not_exact']+=1
    assert pos==len(data) and left==0
    result=dict(counts=counts,groups=groups,seed=181)
    (dest/'dense_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(counts,flush=True)
    if counts['inside_rne_mismatch']:
        raise RuntimeError('counterexample inside candidate domain; inspect dense.csv')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    binary,folder=sys.argv[1:]
    out=Path(folder)
    packed,rows=build()
    if binary=='--replay':
        assert (out/'inputs.bin').read_bytes()==packed
    else:
        (out/'inputs.bin').write_bytes(packed)
        raw=subprocess.check_output([binary],input=packed)
        (out/'answers.bin').write_bytes(raw)
        log=out/'memcheck.log'
        again=subprocess.check_output(['/usr/local/cuda-13.4/bin/compute-sanitizer','--tool','memcheck',
                                       '--error-exitcode','99','--log-file',log,binary],input=packed)
        assert raw==again and 'ERROR SUMMARY: 0 errors' in log.read_text()
    if binary=='--replay':
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            verify(out,packed,rows,dest)
            for file in ('dense.csv','dense_summary.json'):
                assert (out/file).read_bytes()==(dest/file).read_bytes()
            assert 'ERROR SUMMARY: 0 errors' in (out/'memcheck.log').read_text()
    else:
        verify(out,packed,rows,out)
