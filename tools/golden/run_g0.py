"""Rebuild from a fresh preset cache and retain timestamped arithmetic evidence."""
import datetime
import os
from pathlib import Path
import shlex
import subprocess
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
out = root/'experiments'/f'{datetime.date.today()}_g0'
out.mkdir(parents=True, exist_ok=True)
start = time.monotonic()
with (out/'run.log').open('w') as log:
    def record(line):
        print(datetime.datetime.now().astimezone().isoformat(), line, file=log, flush=True)

    def run(cmd, expected=0):
        record(cmd)
        with subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                record(line.rstrip())
        if proc.returncode != expected:
            raise RuntimeError(f'{cmd} returned {proc.returncode}')

    record('START')
    try:
        run('cmake --preset cpu-181 --fresh')
        run('cmake --build --preset cpu-181 --clean-first')
        run('ctest --preset cpu-181 -L unit')
        run('python3 -B -m unittest discover -s tests/integer_oracle')
        run('python3 -B tools/golden/dump_golden.py --out build/golden-replay')
        run('diff -qr tests/integer_oracle/golden build/golden-replay')
        run('cmake -S . -B build/missing-gmp -DRESIDUUM_ENABLE_ORACLE=ON -DGMP_INCLUDE_DIR=', 1)
        if 'Missing GMP headers or library' not in (out/'run.log').read_text():
            raise RuntimeError('unexpected configuration failure')
        run('cmake --preset compile-only-sm89-sm86')
        run('cmake --build --preset compile-only-sm89-sm86 --clean-first --verbose')
    except Exception:
        record(f'END failed {time.monotonic()-start:.2f}s')
        raise
    record(f'END passed {time.monotonic()-start:.2f}s')
