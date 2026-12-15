"""Offline check of the gridpath exploration judge (gridpath_judge.py) on saved memory deltas.

usage: python validate_judge.py OUT_JSONL EPISODES_JSONL [EPISODES_JSONL ...] [--limit N] [--seed S]
Scores (memory_before -> memory_after) of every memory turn with the judge and stores the dims next to
the turn's outcome. Then prints the score distribution, and the mean score of turns split by whether the
path got longer in that turn and in the next 3 turns (the K of the WRITE improvement reward).
"""
import argparse, asyncio, collections, json, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gridpath_judge as J

def load(paths):
    rows = []
    for p in paths:
        for l in open(p):
            if l.strip():
                r = json.loads(l); r["_src"] = Path(p).stem; rows.append(r)
    return rows

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("episodes", nargs="+")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [r for r in load(a.episodes) if r.get("memory_after")]
    chains = collections.defaultdict(dict)
    for r in rows: chains[(r["_src"], r["grid"], r["chain"])][r["turn"]] = r
    items = []
    for (src, g, c), tt in chains.items():
        prev_best = None
        for t in sorted(tt):
            r = tt[t]; pb = r["len0"] if prev_best is None else prev_best
            later = [tt[u]["chain_best_len"] for u in range(t + 1, t + 4) if u in tt]
            items.append({"src": src, "grid": g, "chain": c, "turn": t, "kind": r["kind"],
                          "improved": r["chain_best_len"] > pb,
                          "improved_next3": bool(later) and max(later) > r["chain_best_len"],
                          "has_next3": bool(later),
                          "prev": r.get("memory_before") or "", "cur": r["memory_after"]})
            prev_best = r["chain_best_len"]
    if a.limit:
        random.Random(a.seed).shuffle(items); items = items[: a.limit]
    res = await asyncio.gather(*[J.judge_explore(it["prev"], it["cur"]) for it in items])
    with open(a.out, "w") as fh:
        for it, r in zip(items, res):
            it = {k: v for k, v in it.items() if k not in ("prev", "cur")}
            it["judge"] = r; fh.write(json.dumps(it) + "\n")
    ok = [(it, r) for it, r in zip(items, res) if r]
    print(f"judged {len(ok)}/{len(items)}")
    for src in sorted({it["src"] for it, _ in ok}):
        sub = [(it, r) for it, r in ok if it["src"] == src]
        print(f"== {src}: n={len(sub)} mean explore_score {st.mean(r['explore_score'] for _, r in sub):.3f}")
        for d in J._DIMS:
            print(f"   {d:22s} dist {sorted(collections.Counter(r[d] for _, r in sub).items())}")
        for key in ("improved", "improved_next3"):
            for v in (True, False):
                xs = [r["explore_score"] for it, r in sub if it[key] == v and (key != "improved_next3" or it["has_next3"])]
                if xs: print(f"   {key}={v!s:5s} n={len(xs):4d} mean score {st.mean(xs):.3f}")

asyncio.run(main())
