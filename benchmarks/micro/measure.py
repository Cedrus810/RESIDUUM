"""C0 admission, aggregation and resume. No benchmarking on import."""
import csv
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import threading
import tempfile
import shutil
import struct

MODES = ('mma_f16_f32acc mma_f16_f16acc mma_bf16_f32acc mma_tf32 mma_fp8 '
         'mma_e5m2 mma_int8 mma_int4 mma_mxfp8 mma_mxfp4 fp32_fma fp64_fma fp32_fma_dep imad_lo '
         'imad_wide imad_hi concurrency fp64_plus_mma fp64_plus_mma_streams mem_read mem_write mem_copy').split()
OPS = ['HMMA.16816.F32','HMMA.16816.F16','HMMA.16816.F32.BF16','HMMA.1688.F32.TF32',
       'QMMA.16832.F32.E4M3.E4M3','QMMA.16832.F32.E5M2.E5M2','IMMA.16832.S8.S8',
       'IMMA.16864.S4.S4','QMMA.SF.16832.F32.E4M3.E4M3.E8','OMMA.SF.16864.F32.E2M1.E2M1.E8','FFMA','DFMA','FFMA','IMAD','IMAD.WIDE.U32','IMAD.HI.U32',
       'FFMA IMMA.16832.S8.S8','DFMA IMMA.16832.S8.S8']
DEPTH = [16,16,16,8,32,32,32,64,32,64]
JOBS = [(i,r) for i in range(len(MODES)) for r in
        ((0,1) if i<10 or 16<=i<=18 else (0,))]
FIELDS = 'mode variant c2 status loops tc_loops duration_ms solo_a_ms solo_b_ms overlap shape unit median p10 p90 secondary_TOPS secondary_p10 secondary_p90 primary_pct primary_drop_pct secondary_pct warp_a_cycles warp_b_cycles cycles_per_dep_fma'.split()


def inspect_sass(text):
    kernels = {}
    memory = {}
    for block in text.split('Function : ')[1:]:
        match = re.match(r'_Z6kernelILi(\d+)E',block)
        mem = re.match(r'_Z9bandwidthILi(\d+)E',block)
        if mem:
            memory[int(mem[1])] = block
        if match:
            kernels[int(match[1])] = Counter(re.findall(
                r'/\*\w+\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_.]+)',block))
    allowed = {}
    for i,ops in enumerate(OPS):
        counts = kernels.get(i,{})
        allowed[MODES[i]] = (all(counts.get(op,0)>=4 for op in ops.split())
                             and not any(op.startswith('CALL') for op in counts))
    for i,ops in enumerate([['LDG.'],['STG.'],['LDG.','STG.']]):
        allowed[MODES[19+i]]=all(op in memory.get(i,'') for op in ops)
    allowed[MODES[18]] = allowed['fp64_fma'] and allowed['mma_int8']
    return allowed


def stats(xs):
    if len(xs)!=20 or not all(math.isfinite(x) and x>0 for x in xs):
        raise ValueError('expected 20 positive finite samples')
    q = statistics.quantiles(xs,n=10,method='inclusive')
    return statistics.median(xs),q[0],q[8]


def save(out,rows):
    tmp=out/'results.csv.part'
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    tmp.replace(out/'results.csv')


def load(out):
    if not (out/'results.csv').exists():
        return {}
    with (out/'results.csv').open() as f:
        rows=list(csv.DictReader(f))
    if [(r['mode'],r['variant']) for r in rows]!=[key(*j) for j in JOBS[:len(rows)]]:
        raise ValueError('invalid resume order')
    return {(r['mode'],r['variant']):r for r in rows}


def idle():
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                '--format=csv,noheader'],text=True).strip():
        raise RuntimeError('GPU occupied; stopping before measurement')


def telemetry():
    return subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm',
                                     '--format=csv,noheader,nounits'],text=True).strip()


def check_instructions(out):
    allowed=inspect_sass((out/'sass.txt').read_text())
    (out/'admission.json').write_text(json.dumps(allowed,indent=2)+'\n')
    print('SASS',allowed,flush=True)
    if any(not ok and mode!='mma_int4' for mode,ok in allowed.items()):
        raise RuntimeError('unexpected instruction stream')
    return allowed


def key(i,r):
    return MODES[i], ('random' if r else 'ones') if i<10 or 16<=i<=18 else 'base'


def overlap(a,b,mix):
    return (a+b-mix)/min(a,b)


def adjust(loops,ms,target=65):
    if not math.isfinite(ms) or ms<=0:
        raise ValueError('invalid timing')
    return min(100_000_001,max(1,round(loops*min(32,target/ms))))|1


def steady(readings):
    # Provisional stationarity filter, to be reviewed against the pilot trace.
    if len(readings)<10 or readings[-1][0]-readings[0][0]<5:
        return False
    recent=readings[-10:]
    for j,tol in [(1,2.0),(2,0.08),(3,0.03)]:
        x=[v[j] for v in recent]
        if not all(math.isfinite(u) for u in x):
            return False
        if max(x)-min(x)>(tol if j==1 else tol*statistics.median(x)):
            return False
    return True


def summarize(i,r,loops,tc,samples,solos=None,cycles=None):
    mode,variant=key(i,r)
    mixed=16<=i<=18
    row=dict(mode=mode,variant=variant,c2=int((i<9 and r) or (10<=i<=15 and i!=12)),
             loops=loops,tc_loops=tc,status='ok',shape=f'm16n8k{DEPTH[i]}' if i<10 else
             'SIMT+m16n8k32' if mixed else 'memory' if i>=19 else 'SIMT',
             unit='GB/s' if i>=19 else 'TOPS' if i in (6,7,13,14,15) else 'TFLOP/s')
    times=[s[0] for s in samples]
    row['duration_ms']=stats(times)[0]
    if min(times)<30:
        raise ValueError('sample below 30 ms')
    def amount(s):
        if i>=19:
            return s[3]*4*(2 if i==21 else 1)*loops/1e6
        factor=32*DEPTH[i] if i<10 else 2 if i==12 else 16
        return s[1]*256*loops*factor/1e9
    row['median'],row['p10'],row['p90']=stats([amount(s)/s[0] for s in samples])
    if mixed:
        row['secondary_TOPS'],row['secondary_p10'],row['secondary_p90']=stats(
            [s[2]*256*tc*32*32/(s[0]*1e9) for s in samples])
        a,b=solos
        if min(a,b)<30:
            raise ValueError('independent workload below 30 ms')
        if max(a,b)/min(a,b)>1.1:
            row['status']='unbalanced'
        row.update(solo_a_ms=a,solo_b_ms=b,overlap=overlap(a,b,row['duration_ms']),
                   primary_pct=100*a/row['duration_ms'],primary_drop_pct=100*(1-a/row['duration_ms']),
                   secondary_pct=100*b/row['duration_ms'])
    if i==12:
        row['cycles_per_dep_fma']=stats(cycles)[0]
    return row


def warp_cycles(path,samples):
    """Check one record per warp. Do not compare absolute clocks across SMs."""
    groups=[[],[]]
    with path.open('rb') as f:
        for _,na,nb,_,_ in samples:
            data=f.read((na+nb)*8*24)
            spans=[[],[]]
            for start,end,sm,role in struct.iter_unpack('<QQII',data):
                if role>1 or end<=start:
                    raise ValueError('bad warp clock record')
                spans[role].append(end-start)
            for role,blocks in enumerate((na,nb)):
                if len(spans[role])!=8*blocks:
                    raise ValueError('missing warp records')
                groups[role].append(statistics.median(spans[role]))
        if f.read(1):
            raise ValueError('extra warp records')
    return tuple(map(statistics.median,groups))


def run_job(binary,out,i,r):
    name,variant=key(i,r)
    stem=f'{name}_{variant}'
    mixed=16<=i<=18
    with tempfile.TemporaryDirectory() as folder, (out/(stem+'.jsonl')).open('w') as trace:
        with subprocess.Popen([binary,'--serve'],cwd=folder,text=True,stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            stop=threading.Event()
            readings=[]
            lock=threading.Lock()
            def monitor():
                while not stop.is_set():
                    raw=telemetry()
                    values=(time.monotonic(),*map(float,raw.split(',')[1:]))
                    readings.append(values)
                    with lock:
                        print(json.dumps(['telemetry',raw,values]),file=trace,flush=True)
                    stop.wait(.3)
            thread=threading.Thread(target=monitor,daemon=True)
            def sample(part=0,save=False):
                print(i,r,part,a,b,int(save),file=proc.stdin,flush=True)
                data=proc.stdout.readline().split()
                if len(data)!=5:
                    raise RuntimeError('micro process failed')
                result=(float(data[0]),*map(int,data[1:]))
                with lock:
                    print(json.dumps(['event',time.monotonic(),part,a,b,save,result]),file=trace)
                return result
            try:
                a,b=(1 if i>=19 else 513),513
                for _ in range(10):
                    ma=statistics.median(sample(int(mixed))[0] for _ in range(3))
                    mb=statistics.median(sample(2)[0] for _ in range(3)) if mixed else ma
                    if min(ma,mb)>=45 and max(ma,mb)<=100 and max(ma,mb)/min(ma,mb)<=1.08:
                        break
                    a=adjust(a,ma)
                    if mixed:
                        b=adjust(b,mb)
                else:
                    raise RuntimeError('could not calibrate')
                thread.start()
                start=time.monotonic()
                unsteady=False
                while not steady(readings):
                    sample()
                    if not thread.is_alive():
                        raise RuntimeError('telemetry stopped')
                    if time.monotonic()-start>30:
                        unsteady=True  # recorded, not a stop condition
                        break
                solos=None
                if mixed:
                    # Alternate same-size independent workloads to reduce drift.
                    pairs=[(sample(1)[0],sample(2)[0]) for _ in range(7)]
                    solos=tuple(map(statistics.median,zip(*pairs)))
                for _ in range(5):
                    sample()
                samples=[sample(save=mixed) for _ in range(20)]
                if not thread.is_alive():
                    raise RuntimeError('telemetry stopped')
                unsteady=unsteady or not steady(readings)
                cycles=[sample(1)[4]/a for _ in range(20)] if i==12 else None
            finally:
                stop.set()
                if thread.ident is not None:
                    thread.join()
                proc.stdin.close()
        if proc.returncode:
            raise RuntimeError('device error')
        row=summarize(i,r,a,b,samples,solos,cycles)
        if unsteady:
            row['status']=('unsteady' if row['status']=='ok' else row['status']+'+unsteady')
        if mixed:
            path=Path(folder)/'warps.bin'
            if path.stat().st_size!=sum((s[1]+s[2])*8*24 for s in samples):
                raise RuntimeError('truncated warp records')
            row['warp_a_cycles'],row['warp_b_cycles']=warp_cycles(path,samples)
            shutil.copyfile(path,out/(stem+'.warps.bin'))
        return row


def main(binary,out):
    allowed=check_instructions(out)
    device=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,pci.bus_id,power.limit',
                                   '--format=csv,noheader'],text=True).strip()
    if '5090' not in device or '\n' in device:
        raise RuntimeError('expected only one RTX 5090')
    fp=dict(device=device,nvcc=subprocess.check_output(['/usr/local/cuda-13.4/bin/nvcc','--version'],text=True),
            allowed=allowed,warmup=5,repeats=20,timing='CUDA events',protocol=2,
            sources={p:Path('benchmarks/micro',p).read_text() for p in
                     ['atoms.cuh','operands.cuh','roofline.cu','run_micro.sh','measure.py']})
    path=out/'fingerprint.json'
    if path.exists() and json.loads(path.read_text())!=fp:
        raise RuntimeError('resume fingerprint differs')
    if not path.exists():
        path.write_text(json.dumps(fp,indent=2))
    rows=load(out)
    for i,r in JOBS:
        name,variant=k=key(i,r)
        if k in rows:
            continue
        if not allowed[name]:
            rows[k]=dict(mode=name,variant=variant,status='unavailable',c2=0)
        else:
            idle()
            print('START',k,flush=True)
            try:
                rows[k]=run_job(binary.resolve(),out,i,r)
            except (RuntimeError,ValueError,OSError) as e:
                # One mode failing must not cost the rest of the run.
                rows[k]=dict(mode=name,variant=variant,status=f'rejected:{e}',c2=0)
            idle()
            print('END',rows[k],flush=True)
        save(out,rows)


if __name__=='__main__':
    if sys.argv[1]=='--inspect':
        check_instructions(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]),Path(sys.argv[2]))
