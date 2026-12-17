"""Replay the CPU inputs and independently decode every packed lane operand."""
import csv
import json
from pathlib import Path
import struct
import sys

from tc_cases import FORMATS,cases,output
from tc_report import summarize


def decode(name,bits):
    w,f,bias,_=FORMATS[name]
    if not bias:
        return bits-(1<<w) if bits>>(w-1) else bits
    if w==32:
        return struct.unpack('<f',struct.pack('<I',bits))[0]
    sign = -1 if bits>>(w-1) else 1
    exponent = (bits&((1<<(w-1))-1))>>f
    fraction = bits&((1<<f)-1)
    return sign*(fraction/(1<<f)+int(exponent!=0))*2.**(max(1,exponent)-bias)


def dot(name,words):
    w=FORMATS[name][0]
    result=0
    for k in range(256//w):
        i,b=divmod(k*w,32)
        x,y=(decode(name,(words[j]>>b)&((1<<w)-1)) for j in (i,i+8))
        shift=8*(k//32)
        scale=sum(((v>>shift)&255)-127 for v in words[16:]) if name.startswith('mx') else 0
        result+=x*y*2.**scale
    return result


def verify(out):
    report=json.loads((out/'summary.json').read_text())
    with (out/'observations.csv').open() as f:
        table=list(csv.reader(f))[1:]
    data=(out/'inputs.bin').read_bytes()
    results=(out/'answers.bin').read_bytes()
    pos=i=0
    for name in FORMATS:
        samples=list(cases(name))
        assert struct.unpack_from('<I',data,pos)[0]==len(samples)
        pos+=4
        obs=[]
        for label,packed,first,full in samples:
            assert data[pos:pos+148]==packed
            regs=struct.unpack('<37I',packed)
            initial=struct.unpack('<e' if name=='half_acc' else '<f',
                                  packed[144:146] if name=='half_acc' else packed[144:])[0]
            v=initial+dot(name,regs[:18])
            assert output(name,v)==first and output(name,v+dot(name,regs[18:36]))==full
            a,b,mask=struct.unpack_from('<III',results,i*12)
            assert mask==0 and table[i]==[name,label,*map(str,[first,full,a,b,mask])]
            obs.append((label,first,full,a,b))
            pos+=148
            i+=1
        assert summarize(name,obs)==report[name]
        assert report[name]['product']['rne_mismatches']==0
    assert pos==len(data) and i==len(table) and i*12==len(results)
    assert 'ERROR SUMMARY: 0 errors' in (out/'memcheck.log').read_text()
    print('verified',i,'cases and',len(report),'configurations')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('verification requires Python assertions')
    verify(Path(sys.argv[1]))
