"""Per-grid progress of running gridpath chains: the last finished turn of each chain.

usage: python3 chain_progress.py RUN_DIR [ARM ...]   (default arms: carry memory)
A chain shown as "opt@T" reached the optimum at turn T and runs no more turns.
"""

import json
import sys
from collections import defaultdict

run_dir, arms = sys.argv[1], sys.argv[2:] or ["carry", "memory"]
prog = defaultdict(dict)
meta = {}
for arm in arms:
    last = {}
    for line in open(f"{run_dir}/episodes_{arm}.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["grid"], r["chain"])
        if k not in last or r["turn"] > last[k]["turn"]:
            last[k] = r
        meta[r["grid"]] = (r["kind"], r["len0"], r["oracle_len"])
    for (g, c), r in last.items():
        tag = f"opt@{r['turn']}" if r["chain_best_len"] >= r["oracle_len"] else str(r["turn"])
        prog[g][(arm, c)] = (tag, r["chain_best_len"])
order = sorted(meta, key=lambda g: (meta[g][0], int(g.split("g")[-1])))
print(f"{'grid':10} {'kind':12} {'start/opt':9} " + "  ".join(f"{a + ' (turn:best)':34}" for a in arms))
for g in order:
    kind, l0, opt = meta[g]
    cols = []
    for a in arms:
        cells = [prog[g].get((a, c)) for c in range(3)]
        cols.append("  ".join(f"{t}:{b}" if t else "-" for t, b in (x or (None, None) for x in cells)).ljust(34))
    print(f"{g:10} {kind:12} {l0}/{opt:<6} " + "  ".join(cols))
