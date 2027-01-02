"""Join the CPU screen to archived RTX 5090 measurements. No speed extrapolation."""
from pathlib import Path
import csv

here = Path(__file__).resolve().parent
with (here.parent / '2026-12-28_two_fights/raw/results.csv').open() as f:
    raw = list(csv.DictReader(f))
with (here / 'probe.csv').open() as f:
    probe = list(csv.DictReader(f))
with (here / 'check.csv').open() as f:
    check = list(csv.DictReader(f))

assert len(check) == 12 and len(probe) == 24
print('| N | 分布 | 历史 s | CS 原种子 / 新种子 | 分块均值¹ | CS 最大 / RMS | 原生最大 / RMS | 两项都通过 |')
print('|---:|---|---:|---:|---:|---:|---:|---|')
for p, other, e in zip(probe[:12], probe[12:], check):
    n, d = p['n'], p['dist']
    assert all((a['n'], a['dist']) == (n, d) for a in (other, e))
    assert e['cs_s'] == p['cs_s']
    assert all(float(a['cs_ratio']) <= 1 < float(a['prev_ratio']) for a in (p, other))
    dist = ['uniform', 'normal', 'phi=2', 'phi=4'][int(d)]
    rows = [r for r in raw if r['n'] == n and r['dist'] == dist and r['method'] == 'cublas_native']
    assert len(rows) == 3 and all(r['status'] == 'ok' for r in rows)
    m, r = (max(float(a[k]) for a in rows)*2**53 for k in ('wide_e_elem','wide_e_rms'))
    x, y = float(e['max_u']), float(e['rms_u'])
    print(f"| {n} | {dist} | {p['old_s']} | {p['cs_s']} / {other['cs_s']} | "
          f"{float(p['tile_mean']):.3f} | {x:.4g} / {y:.4g} | {m:.4g} / {r:.4g} | "
          f"{'是' if x<=m and y<=r else '否'} |")
