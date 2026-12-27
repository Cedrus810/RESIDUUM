"""Old against new from run.sh compare: medians of all rounds; faster or slower only if every
round of one version lies on the same side of every round of the other."""
import collections, pathlib, statistics, sys
out = pathlib.Path(sys.argv[1])
COLS = "scan sync bound encode modgemm crt".split()


def rows(path):
    for line in path.read_text().splitlines():
        kind, dist, n, s, note, *ms = line.split(",")
        yield (kind, dist, int(n)), int(s), note, [float(x) for x in ms]


def medians(files):
    seen = collections.defaultdict(list)
    for f in files:
        for key, s, note, ms in rows(f):
            seen[key].append((s, note, ms))
    return seen


def verdict(old, new):
    a, b = [x[2][0] for x in old], [x[2][0] for x in new]
    if max(b) < min(a) or max(a) < min(b):
        return f"{statistics.median(b) / statistics.median(a) - 1:+.1%}"
    return "未分出"


if __name__ == "__main__":
    old, new = (medians(sorted(out.glob(f"{v}_[0-9].csv"))) for v in ("build_zl", "build_opt"))
    print("| 算例 | 分布 | N | 旧 ms（模数） | 新 ms（模数） | 用时变化 | 新，分段 | 新计划 |\n|" + "---|" * 8)
    for key in old:
        if key not in new:
            continue
        a, b = (statistics.median(x[2][0] for x in v[key]) for v in (old, new))
        part = " ".join(f"{c} {statistics.median(x[2][3 + i] for x in old[key]):.2f}→{statistics.median(x[2][3 + i] for x in new[key]):.2f}"
                        for i, c in enumerate(COLS))
        print(f"| {key[0]} | {key[1]} | {key[2]} | {a:.3f}（{old[key][0][0]}） | {b:.3f}（{new[key][0][0]}） "
              f"| {verdict(old[key], new[key])} | {part} | {new[key][0][1]} |")
    print("\n| M 分组 | N | ms，各轮 | 模乘 ms |\n|---|---|---|---|")
    for g in (2, 4, 6, 8, 12, 16):
        for n in (4096, 8192):
            r = [x for f in sorted(out.glob(f"group{g}_{n}_*.csv")) for x in rows(f) if x[0][0] == "dgemm"]
            if r:
                print(f"| {g} | {n} | {' / '.join(f'{x[3][0]:.3f}' for x in r)} | {' / '.join(f'{x[3][7]:.3f}' for x in r)} |")
    print("\n| 流水线 线程×列 | N | β | ms，中位数 [p10, p90] |\n|---|---|---|---|")
    for f in sorted(out.glob("host_*.csv")):
        for line in f.read_text().splitlines()[1:]:
            m, _, _, beta, _, med, p10, p90 = line.split(",")
            print(f"| {f.stem.split('_', 2)[2]} | {m} | {beta} | {med} [{p10}, {p90}] |")
