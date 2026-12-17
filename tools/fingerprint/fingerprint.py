"""Collect device 0 by PCI bus ID and retain each MMA answer."""
import json
from pathlib import Path
import subprocess
import sys


def collect(build, cuda, out):
    binary = build / 'residuum_fingerprint'
    probe = subprocess.run([binary], stdout=subprocess.PIPE, text=True)
    (out/'probe.json').write_text(probe.stdout)
    probe.check_returncode()
    data = json.loads(probe.stdout)
    fields = ['name', 'driver_version', 'memory.total', 'pcie.link.gen.current',
              'pcie.link.width.current', 'power.limit', 'temperature.gpu', 'ecc.mode.current']
    raw = subprocess.check_output(['nvidia-smi', '-i', data['pci_bus'],
                                   '--query-gpu='+','.join(fields),
                                   '--format=csv,noheader,nounits'], text=True)
    print(raw, flush=True)
    values = [v.strip() for v in raw.split(',')]
    data['nvidia_smi'] = dict(zip(fields, [None if v in ('[N/A]', 'N/A', '[Not Supported]') else v
                                          for v in values], strict=True))
    data['compiler'] = subprocess.check_output([cuda/'bin/nvcc','--version'], text=True).strip()
    data['build_commands'] = subprocess.check_output(
        ['ninja','-C',build,'-t','commands','residuum_fingerprint'], text=True).splitlines()
    data.update(cutlass_commit=None, git_sha=None)
    if '5090' not in values[0] or (data['sm_major'],data['sm_minor']) != (12,0):
        raise RuntimeError('unexpected GPU')
    if not data['mma_s8_m16n8k32'] or len(data['cases']) != 3:
        raise RuntimeError('missing MMA result')
    for case, target in zip(data['cases'], (516128,524288,None), strict=True):
        actual = case['actual']
        if len(actual)!=128 or actual!=case['expected'] or (target and actual!=[target]*128):
            raise RuntimeError('MMA mismatch')
        print('MMA', target or 'random', '128/128 matched', actual[:4], flush=True)
    log = out/'memcheck.log'
    checked = subprocess.run([cuda/'bin/compute-sanitizer','--tool','memcheck',
                              '--error-exitcode','99','--log-file',log,binary], text=True, capture_output=True)
    (out/'memcheck.stdout').write_text(checked.stdout)
    print(checked.stderr, flush=True)
    checked.check_returncode()
    summary = log.read_text()
    print(summary, flush=True)
    if 'ERROR SUMMARY: 0 errors' not in summary or json.loads(checked.stdout)['cases']!=data['cases']:
        raise RuntimeError('sanitizer verification failed')
    data['memcheck_errors'] = 0
    (out/'fingerprint.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    collect(*map(Path, sys.argv[1:]))
