"""Extract per-turn action logs from gridpath transcripts (run where /data is mounted).

usage: python3 extract_turn_logs.py RUN_DIR/episodes_memory.jsonl > logs.jsonl
For each episode row: the tool calls with their results (thinking removed), nudges, and the
first reasoning block (truncated) so a viewer can show how the turn used the memory.
"""

import gzip
import json
import re
import sys

CALL = re.compile(r"<function=([A-Za-z_]+)>(.*?)</function>", re.S)
PARAM = re.compile(r"<parameter=([A-Za-z_]+)>\s*(.*?)\s*</parameter>", re.S)
RESP = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)


def parse(text):
    blocks = text.split("<|im_start|>")
    actions, first_think = [], None
    pending = []
    for b in blocks:
        if b.startswith("assistant"):
            body = b[len("assistant") :]
            if "</think>" in body:
                think, vis = body.split("</think>", 1)
            else:
                think, vis = body, ""
            think = think.replace("<think>", "").strip()
            if first_think is None and think:
                first_think = think[:2500] + (" ..." if len(think) > 2500 else "")
            pending = []
            for name, inner in CALL.findall(vis):
                args = ", ".join(f"{k}={v}" for k, v in PARAM.findall(inner))
                pending.append([name, args, None])
                actions.append(pending[-1])
        elif b.startswith("user"):
            resps = RESP.findall(b)
            if resps:
                for a, r in zip(pending, resps):  # noqa: B905 (runs on python 3.9)
                    a[2] = r[:400]
            elif actions or first_think is not None:
                msg = b[len("user") :].replace("<|im_end|>", "").strip()
                actions.append(["(nudge)", "", msg[:300]])
            pending = []
    return actions, first_think


for line in open(sys.argv[1]):
    r = json.loads(line)
    try:
        text = gzip.open(r["transcript"], "rt").read()
    except OSError:
        continue
    actions, think = parse(text)
    print(json.dumps({"grid": r["grid"], "chain": r["chain"], "turn": r["turn"], "actions": actions, "first_think": think}))
