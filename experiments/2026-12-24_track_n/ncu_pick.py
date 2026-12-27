"""Heaviest launch of a kernel in the first half of an nsys trace: ncu_pick.py FILE.sqlite KERNEL... -> 'KERNEL SKIP MS'."""
import sqlite3, sys
c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
for name in sys.argv[2:]:
    v = [t for (t,) in c.execute("select k.end-k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName "
                                 "where s.value=? order by k.start", (name,))]
    half = v[: max(1, len(v) // 2)]          # dft.py runs everything twice
    i = max(range(len(half)), key=half.__getitem__)
    print(name, i, f"{half[i] / 1e6:.1f}")
