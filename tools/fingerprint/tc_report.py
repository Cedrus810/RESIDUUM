"""Run SM120a numerical observations without collecting timings."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
from tc_cases import FORMATS,cases


def summarize(name, observations):
    summary = {'count':len(observations)}
    for family in ('product','within','across','normalized_within','normalized_across','scaled','signed_extreme','same_scale'):
        rows = [r for r in observations if r[0].split('/')[0]==family]
        if not rows:
            continue
        failed = [r for r in rows if r[1:3]!=r[3:5]]
        summary[family] = dict(total=len(rows),rne_mismatches=len(failed))
        if family in ('within','across','normalized_within','normalized_across','scaled'):
            group = {}
            for r in rows:
                key,t = r[0].rsplit('/',1)
                record = group.setdefault(key,dict(last_tested=-1,first_mismatch=None))
                record['last_tested']=int(t)
                if key.endswith('/1/1') or key.endswith('/-1/1') or family=='scaled':
                    scale = -14 if family.startswith('normalized') else 0
                    bits = r[4]
                    if name.startswith('int'):
                        value = bits
                    elif name=='half_acc':
                        value = struct.unpack('<e',bits.to_bytes(2,'little'))[0]
                    else:
                        value = struct.unpack('<f',bits.to_bytes(4,'little'))[0]
                    record.setdefault('first_loss',None)
                    if value == 2**(int(t)+scale) and record['first_loss'] is None:
                        record['first_loss']=int(t)
                if r in failed and record['first_mismatch'] is None:
                    record['first_mismatch']=int(t)
            summary[family]['scan']=group
    summary['directed'] = {r[0]:[hex(r[2]),hex(r[4])] for r in observations
                           if r[0].startswith(('tie','sub','overflow'))}
    return summary


def main(binary, out):
    groups = {name:list(cases(name)) for name in FORMATS}
    buf = b''.join(struct.pack('<I',len(rows))+b''.join(r[1] for r in rows)
                   for rows in groups.values())
    (out/'inputs.bin').write_bytes(buf)
    raw = subprocess.check_output([binary],input=buf)
    (out/'answers.bin').write_bytes(raw)
    if len(raw)!=12*sum(map(len,groups.values())):
        raise RuntimeError('unexpected output size')
    answers = iter(struct.iter_unpack('<III',raw))
    summary = {}
    with (out/'observations.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['format','case','rne_first','rne_full','gpu_first','gpu_final','bad_lane_mask'])
        for name,rows in groups.items():
            obs = []
            for label,_,first,full in rows:
                a,b,mask=next(answers)
                writer.writerow([name,label,first,full,a,b,mask])
                if mask:
                    raise RuntimeError(f'nonuniform tile {name} {label} mask={mask:x}')
                obs.append((label,first,full,a,b))
            summary[name]=summarize(name,obs)
            print(name,len(rows),summary[name]['product'],summary[name]['directed'],flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    log = out/'memcheck.log'
    replay = subprocess.check_output(['/usr/local/cuda-13.4/bin/compute-sanitizer','--tool','memcheck',
                                     '--error-exitcode','99','--log-file',log,binary],input=buf)
    if replay!=raw or 'ERROR SUMMARY: 0 errors' not in log.read_text():
        raise RuntimeError('memcheck or replay mismatch')
    print(log.read_text())


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
