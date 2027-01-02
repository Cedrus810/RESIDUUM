"""FFMAs between neighbouring MMAs in every loop body: python3 sass.py FILE.sass"""
import re
import sys
from collections import Counter

for block in open(sys.argv[1]).read().split("Function : ")[1:]:
    name = block.split()[0]
    m = re.match(r"_Z6kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E", name)
    if not m:
        continue
    src, chains, d, role = map(int, m.groups())
    code = re.findall(r"/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\w+\s+)?([A-Z][\w.]*)([^;]*);", block)
    at = {int(a, 16): i for i, (a, _, _) in enumerate(code)}
    print(f"src{src} chains{chains} d{d} " + "none same odd four pure".split()[role])
    for i, (_, op, args) in enumerate(code):
        t = re.search(r"0x([0-9a-f]+)", args)
        if not op.startswith("BRA") or not t or at.get(int(t[1], 16), i) >= i:
            continue
        ops = [o for _, o, _ in code[at[int(t[1], 16)]:i + 1]]
        kind = ["F" if o.startswith("FFMA") else "M" if o.startswith("IMMA") else "x" for o in ops]
        gaps, n = [], None
        for k in kind + kind:  # around the back edge
            if k == "M":
                gaps.append(n)
                n = 0
            elif k == "F" and n is not None:
                n += 1
        gaps = [g for g in gaps if g is not None][:kind.count("M")]
        other = Counter(o.split(".")[0] for o, k in zip(ops, kind) if k == "x")
        srcs = Counter(len(set(re.findall(r"\bR\d+\b", a.split(",", 1)[1])))
                       for _, o, a in code[at[int(t[1], 16)]:i + 1] if o.startswith("FFMA"))
        print("   ", dict(ffma=kind.count("F"), mma=kind.count("M")), "gaps", dict(Counter(gaps)),
              "distinct sources", dict(srcs), "other", dict(other))
