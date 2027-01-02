"""Run on gpu-host from the project root. No persistent PATH or install changes."""
from datetime import datetime
from pathlib import Path
import subprocess
import time

start = time.monotonic()
out = Path('experiments') / (datetime.now().strftime('%Y-%m-%d_fingerprint_fulda_%H%M%S'))
out.mkdir(parents=True, exist_ok=False)
print(out, flush=True)
with (out/'run.log').open('w') as log:
    def record(s):
        print(datetime.now().astimezone().isoformat(), s, file=log, flush=True)
        print(s, flush=True)
    record('START')
    cmd = ['bash','tools/fingerprint/portable.sh','bash','tools/fingerprint/run.sh',str(out)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            record(line.rstrip())
    record(f'END exit={proc.returncode} {time.monotonic()-start:.2f}s')
    raise SystemExit(proc.returncode)
