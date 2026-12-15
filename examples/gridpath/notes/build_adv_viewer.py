"""Build the adversarial-start thinking-trace viewer (one HTML file with the traces embedded).

  python build_adv_viewer.py --episodes RUN/episodes_carry.jsonl --picks ref-g12:0,ref-g14:1,ref-g34:2 \
      --stats-runs A.jsonl B.jsonl ... --template adv_viewer_template.html --out adv_thinking_viewer.html \
      [--data-out adv_viewer_data.json]

Each pick is a chain (grid:chain); the page shows its first --turns turns, each followed by the memory written after it. Steps = assistant messages: thinking, any text outside the
thinking, tool calls with their responses (toggle effects recorded so the page can replay the grid).
"""
import argparse
import bisect
import collections
import gzip
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALL_RE = re.compile(r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", re.S)
RESP_RE = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)
TOG_RE = re.compile(r"\(row (\d+), column (\d+)\) is now ([*.])")


def parse_transcript(text: str, tok):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [a for a, _ in enc["offset_mapping"]]

    def ctx_at(ch: int) -> int:
        return bisect.bisect_left(starts, ch)

    pos, msgs = 0, []
    for part in text.split("<|im_start|>"):
        msgs.append((pos, part))
        pos += len(part) + len("<|im_start|>")
    prompt = next(p for _, p in msgs if p.startswith("user\n"))[len("user\n"):].replace("<|im_end|>", "").strip()
    steps, pending = [], []
    for off, part in msgs:
        if part.startswith("assistant\n"):
            body = part[len("assistant\n"):]
            ended = "<|im_end|>" in body
            body = body.replace("<|im_end|>", "")
            m = re.search(r"<think>\n?(.*?)(</think>|$)", body, re.S)
            think = m.group(1).strip() if m else ""
            rest = body[m.end():] if m else body
            calls = []
            for name, args in CALL_RE.findall(rest):
                a = {}
                for k, v in PARAM_RE.findall(args):
                    a[k] = int(v) if re.fullmatch(r"-?\d+", v.strip()) else v.strip()
                calls.append({"name": name, "args": a, "resp": None, "eff": None})
            say = CALL_RE.sub("", rest).strip()
            steps.append({
                "ctx": ctx_at(off),
                "think": think,
                "think_tokens": len(tok(think, add_special_tokens=False)["input_ids"]) if think else 0,
                "say": say,
                "calls": calls,
                "cut": not ended,
                "notes": [],
            })
            pending = list(calls)
        elif part.startswith("user\n") and steps:
            body = part[len("user\n"):].replace("<|im_end|>", "")
            resps = RESP_RE.findall(body)
            if not resps:  # a nudge from the environment
                steps[-1]["notes"].append(body.strip())
                continue
            for c, r in zip(pending, resps):
                c["resp"] = r.strip()
                if c["name"] == "toggle":
                    mt = TOG_RE.search(r)
                    if mt:
                        c["eff"] = [int(mt.group(1)), int(mt.group(2)), mt.group(3)]
            pending = []
    return prompt, steps, len(starts)


REASON = {"touches": "the path touches itself", "dead_end": "the path is broken", "end_degree": "S or G does not have exactly one marked neighbour", "extra_pieces": "some marked cells are not on the path"}


def fill_final_responses(steps: list, row: dict) -> None:
    """The calls of the episode's last message get no response in the transcript (the episode ended there).
    Submit results come from the episode record, marked as not seen by the model."""
    subs = [s for s in row["submissions"] if not s["implicit"]]
    k = 0
    for st in steps:
        for c in st["calls"]:
            if c["name"] == "submit":
                if c["resp"] is None and k < len(subs):
                    s = subs[k]
                    tail = " (the episode ended here; this result was not shown to the model)"
                    if s["valid"] and s["length"] > row["shown_len"]:
                        c["resp"] = f"a valid path of length {s['length']}{tail}"
                    elif s["valid"]:
                        c["resp"] = f"a valid path of length {s['length']}, but not longer than the start, so it counts as a failure{tail}"
                    else:
                        c["resp"] = f"invalid: {REASON.get(s['reason'], s['reason'])}{tail}"
                k += 1
            elif c["resp"] is None:
                c["resp"] = "(no response recorded: the episode ended with this message)"


def outcome_line(row: dict) -> str:
    subs = [s for s in row["submissions"] if not s["implicit"]]
    words = {"touches": "path touches itself", "dead_end": "path broken", "end_degree": "S/G degree", "extra_pieces": "stray cells"}
    parts = []
    for s in subs:
        if s["valid"]:
            parts.append(f"valid {s['length']}" + (" (longer)" if s["length"] > row["shown_len"] else " (not longer)"))
        else:
            parts.append(f"invalid: {words.get(s['reason'], s['reason'])}")
    return "; ".join(parts) if parts else "no explicit submission"


def stats(paths: list[str]) -> dict:
    rows = []
    for p in paths:
        rows += [r for r in map(json.loads, open(p)) if r["turn"] == 1 and r["kind"] == "adversarial"]
    subs = [s for r in rows for s in r["submissions"] if not s["implicit"]]
    reasons = collections.Counter(s["reason"] for s in subs if not s["valid"])
    return {
        "n": len(rows),
        "runs": len(paths),
        "grids": len({r["grid"] for r in rows}),
        "longer": sum(r["longer"] for r in rows),
        "budget": sum(r["end"] == "budget" for r in rows),
        "subs": len(subs),
        "invalid": sum(not s["valid"] for s in subs),
        "valid_not_longer": sum(s["valid"] and s["length"] <= r["shown_len"] for r in rows for s in r["submissions"] if not s["implicit"]),
        "reasons": dict(reasons.most_common()),
        "ctx_mean": round(sum(r["ctx_tokens"] for r in rows) / len(rows)),
        "calls_mean": round(sum(r["n_calls"] for r in rows) / len(rows), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--turns", type=int, default=2, help="turns shown per example (memory runs: each followed by its memory)")
    ap.add_argument("--grids", default=str(HERE.parent / "data" / "reference36.jsonl"))
    ap.add_argument("--stats-runs", nargs="+", required=True)
    ap.add_argument("--template", default=str(HERE / "adv_viewer_template.html"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-out", default="")
    ap.add_argument("--tokenizer", default="/data/user_data/qixinx/Qwen3.5-4B")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    grids = {r["id"]: r for r in map(json.loads, open(a.grids))}
    rows = {(r["grid"], r["chain"], r["turn"]): r for r in map(json.loads, open(a.episodes))}
    exs = []
    for pick in a.picks.split(","):
        gid, ch = pick.split(":")
        g = grids[gid]
        turns, start = [], g["start"]
        for t in range(1, a.turns + 1):
            row = rows.get((gid, int(ch), t))
            if row is None:
                break
            prompt, steps, total = parse_transcript(gzip.open(row["transcript"], "rt").read(), tok)
            fill_final_responses(steps, row)
            if steps and row["end"] == "budget":  # the runner closes a budget-cut message with <|im_end|>
                steps[-1]["cut"] = True
            turns.append({
                "turn": t,
                "start": start,
                "shown_len": row["shown_len"],
                "best_after": row["chain_best_path"],
                "chain_best_len": row["chain_best_len"],
                "prompt": prompt,
                "result": {
                    "best_len": row["best_len"], "longer": row["longer"], "end": row["end"], "n_calls": row["n_calls"],
                    "toggles": row["toggles"], "ctx_tokens": total, "gen_tokens": row["gen_tokens"],
                    "calls": row["calls"], "outcome": outcome_line(row),
                },
                "steps": steps,
                "memory_after": row.get("memory_after", ""),
                "write_tokens": row.get("write_tokens"),
                "write_finish": row.get("write_finish"),
            })
            start = row["chain_best_path"]
        exs.append({
            "id": f"{gid}-c{ch}",
            "grid_id": gid,
            "grid": {k: g[k] for k in ("size", "walls", "start", "oracle", "len0", "oracle_len", "escape", "keep_star", "shortest_len")},
            "turns": turns,
        })
    data = {"stats": stats(a.stats_runs), "examples": exs}
    if a.data_out:
        Path(a.data_out).write_text(json.dumps(data, indent=1))
    blob = json.dumps(data).replace("</", "<\\/")
    html = Path(a.template).read_text().replace("__TRACE_DATA__", blob)
    Path(a.out).write_text(html)
    print(f"wrote {a.out} ({len(html) / 1e6:.2f} MB), {len(exs)} examples, steps {[[len(t['steps']) for t in e['turns']] for e in exs]}")
    print(json.dumps(data["stats"]))


if __name__ == "__main__":
    main()
