"""How the policy uses the map in the prompt vs probing tools, per episode (from saved full-context transcripts).
usage: python probe_stats.py NAME=EPISODES_JSONL [...] [--examples N]

Per episode: tool calls before the first toggle (every probe there re-reads information the prompt map
already shows), thinking tokens before the first tool call, whether the first thinking block copies the
map rows (and how many copied rows match the real map), toggle errors (wall/S/G/outside), toggles that
undo a toggle of the same cell, and explicit submits that were invalid.
"""
import collections
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grid_env import render  # noqa: E402,F401

PROBES = ("getCell", "getNeighbours", "printGrid", "getPath")
CALL_RE = re.compile(r"<function=(\w+)>(.*?)</function>", re.S)
PARAM_RE = re.compile(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", re.S)
ROW_RE = re.compile(r"^\s*(\d{1,2})\s+((?:[#.*SG]\s*){10})\s*$")
# a statement about one cell in the thinking, e.g. "(6,2)=#", "(6,3) is .", "(5,4) is a wall", "(2,5) is free"
CLAIM_RE = re.compile(r"\((\d{1,2}),\s*(\d{1,2})\)\s*(?:=|is|:)\s*(?:a\s+|an\s+)?(wall|free|empty|path|['\"`]?[#.*SG](?![\w(]))")
WORD = {"wall": "#", "free": ".", "empty": ".", "path": "*"}


def ntok(s: str) -> int:  # rough token count (Qwen ~3.6 chars/token on this text)
    return round(len(s) / 3.6)


def parse(text: str):
    """Assistant turns -> list of (think, [(name, args)]), and the initial user prompt."""
    parts = text.split("<|im_start|>")
    prompt = next(p for p in parts if p.startswith("user\n"))
    turns = []
    for p in parts:
        if not p.startswith("assistant\n"):
            continue
        body = p[len("assistant\n"):]
        m = re.search(r"<think>(.*?)(</think>|$)", body, re.S)
        think = m.group(1) if m else ""
        rest = body[m.end():] if m else body
        calls = [(n, dict(PARAM_RE.findall(a))) for n, a in CALL_RE.findall(rest)]
        turns.append((think, calls))
    return prompt, turns


def map_rows(prompt: str) -> dict[int, str]:
    rows = {}
    for line in prompt.splitlines():
        m = ROW_RE.match(line)
        if m:
            rows[int(m.group(1))] = m.group(2).replace(" ", "")
    return rows


def episode_stats(row: dict) -> dict:
    text = gzip.open(row["transcript"], "rt").read()
    prompt, turns = parse(text)
    real = map_rows(prompt.split("Here is the longest")[-1].split("Here is a valid path")[-1])
    seq = [c for _, cs in turns for c in cs]
    names = [n for n, _ in seq]
    first_t = names.index("toggle") if "toggle" in names else None
    pre = names[:first_t] if first_t is not None else names
    # thinking before the first tool call; thinking before the first toggle
    think_first = ntok(turns[0][0]) if turns else 0
    think_pre_toggle, k = 0, 0
    for th, cs in turns:
        think_pre_toggle += ntok(th)
        k += len(cs)
        if first_t is not None and k > first_t:
            break
    # copied map rows in the first thinking block
    copied = {}
    for line in (turns[0][0] if turns else "").splitlines():
        m = ROW_RE.match(line)
        if m and 1 <= int(m.group(1)) <= 10:
            copied.setdefault(int(m.group(1)), m.group(2).replace(" ", ""))
    copy_ok = sum(copied[r] == real.get(r) for r in copied)
    # cell statements in the thinking before the first toggle (the grid is still the prompt map), and
    # getCell/getNeighbours probes there on cells the model had already stated correctly
    claims = claims_ok = probes_pre = probes_known = 0
    known, k = set(), 0
    for th, cs in turns:
        if first_t is not None and k >= first_t:
            break
        for r, c, v in CLAIM_RE.findall(th):
            r, c = int(r), int(c)
            if not (1 <= r <= 10 and 1 <= c <= 10 and r in real):
                continue
            v = WORD.get(v, v.strip("'\"`"))
            claims += 1
            if real[r][c - 1] == v:
                claims_ok += 1
                known.add((r, c))
        for n, a in cs:
            if first_t is not None and k >= first_t:
                break
            k += 1
            if n in ("getCell", "getNeighbours"):
                probes_pre += 1
                try:
                    probes_known += (int(a.get("row")), int(a.get("col"))) in known
                except (TypeError, ValueError):
                    pass
    # toggles: errors and undos
    tog_cells = [(a.get("row"), a.get("col")) for n, a in seq if n == "toggle"]
    flips = collections.Counter(tog_cells)
    undo = sum(v // 2 for v in flips.values())
    undo_now = sum(tog_cells[i] == tog_cells[i - 1] for i in range(1, len(tog_cells)))
    subs = [s for s in row["submissions"] if not s["implicit"]]
    return {
        "longer": row["longer"],
        "first_call": names[0] if names else None,
        "n_calls": len(names),
        "n_toggle": names.count("toggle"),
        "n_probe": sum(names.count(p) for p in PROBES),
        "probe_by": {p: names.count(p) for p in PROBES},
        "pre_n": len(pre),
        "pre_probe_by": {p: pre.count(p) for p in PROBES},
        "toggled": first_t is not None,
        "think_first": think_first,
        "think_pre_toggle": think_pre_toggle,
        "copied_rows": len(copied),
        "copy_ok": copy_ok,
        "undo_pairs": undo,
        "undo_now": undo_now,
        "claims": claims,
        "claims_ok": claims_ok,
        "probes_pre": probes_pre,
        "probes_known": probes_known,
        "tog_err": text.count("which cannot be toggled") + text.count("is outside the grid"),
        "n_sub": len(subs),
        "n_sub_invalid": sum(not s["valid"] for s in subs),
        "sub_reasons": collections.Counter(s["reason"] for s in subs if not s["valid"]),
    }


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0


def report(name: str, stats: list[dict]) -> None:
    n = len(stats)
    tg = [s for s in stats if s["toggled"]]
    print(f"\n== {name}: {n} episodes ({len(tg)} with a toggle) ==")
    print(f"calls/episode mean {st.mean(s['n_calls'] for s in stats):.1f}; toggles {st.mean(s['n_toggle'] for s in stats):.1f}; "
          f"probes {st.mean(s['n_probe'] for s in stats):.1f} "
          + ", ".join(f"{p} {st.mean(s['probe_by'][p] for s in stats):.1f}" for p in PROBES))
    pre = [s["pre_n"] for s in tg]
    print(f"calls before the first toggle: mean {st.mean(pre):.1f} p50 {pct(pre,.5)} p90 {pct(pre,.9)}; "
          f"0 calls {100*sum(x==0 for x in pre)/len(tg):.0f}%  <=2 {100*sum(x<=2 for x in pre)/len(tg):.0f}%  >=5 {100*sum(x>=5 for x in pre)/len(tg):.0f}%  >=10 {100*sum(x>=10 for x in pre)/len(tg):.0f}%")
    print("  by tool (mean per episode): " + ", ".join(f"{p} {st.mean(s['pre_probe_by'][p] for s in tg):.2f}" for p in PROBES)
          + f"; episodes calling getPath before the first toggle {100*sum(s['pre_probe_by']['getPath']>0 for s in tg)/len(tg):.0f}%, as the very first call {100*sum(s['first_call']=='getPath' for s in tg)/len(tg):.0f}%")
    cl, ok = sum(s["claims"] for s in stats), sum(s["claims_ok"] for s in stats)
    pp, pk = sum(s["probes_pre"] for s in stats), sum(s["probes_known"] for s in stats)
    print(f"cell statements in thinking before the first toggle: {cl/n:.1f} per episode, matching the map {100*ok/max(1,cl):.1f}%; "
          f"getCell/getNeighbours before the first toggle on a cell already stated correctly {100*pk/max(1,pp):.0f}% of {pp}")
    tf = [s["think_first"] for s in stats]
    tp = [s["think_pre_toggle"] for s in tg]
    print(f"thinking before the first tool call: mean {st.mean(tf)/1000:.1f}k p50 {pct(tf,.5)/1000:.1f}k p90 {pct(tf,.9)/1000:.1f}k tokens; "
          f"before the first toggle: mean {st.mean(tp)/1000:.1f}k p50 {pct(tp,.5)/1000:.1f}k")
    cp = [s for s in stats if s["copied_rows"] >= 5]
    tot = sum(s["copied_rows"] for s in cp)
    print(f"first thinking block copies the map (>=5 rows): {100*len(cp)/n:.0f}%; copied rows matching the real map {100*sum(s['copy_ok'] for s in cp)/max(1,tot):.0f}%"
          f"; copies with every row right {100*sum(s['copy_ok']==s['copied_rows'] for s in cp)/max(1,len(cp)):.0f}%")
    print(f"toggles that undo an earlier toggle of the same cell: {sum(2*s['undo_pairs'] for s in stats)/max(1,sum(s['n_toggle'] for s in stats))*100:.0f}% of toggles; "
          f"immediately undone {100*sum(s['undo_now'] for s in stats)/max(1,sum(s['n_toggle'] for s in stats)):.0f}%; toggle errors (wall/S/G/outside) per episode {st.mean(s['tog_err'] for s in stats):.2f}")
    subs = sum(s["n_sub"] for s in stats)
    rs = sum((s["sub_reasons"] for s in stats), collections.Counter())
    print(f"explicit submits {subs}, invalid {100*sum(s['n_sub_invalid'] for s in stats)/max(1,subs):.0f}%: {dict(rs.most_common())}")
    for lab, grp in (("longer", [s for s in tg if s["longer"]]), ("not longer", [s for s in tg if not s["longer"]])):
        if grp:
            print(f"  [{lab} n={len(grp)}] calls before first toggle mean {st.mean(s['pre_n'] for s in grp):.1f}, "
                  f"thinking before first toggle {st.mean(s['think_pre_toggle'] for s in grp)/1000:.1f}k, "
                  f"probes {st.mean(s['n_probe'] for s in grp):.1f}, toggles {st.mean(s['n_toggle'] for s in grp):.1f}")


def main() -> None:
    for spec in sys.argv[1:]:
        name, path = spec.split("=", 1)
        rows = [json.loads(line) for line in open(path) if line.strip()]
        report(name, [episode_stats(r) for r in rows])


if __name__ == "__main__":
    main()
