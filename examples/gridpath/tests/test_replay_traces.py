"""Replay the reference traces through grid_env and compare every prompt and
every tool result byte for byte.

The traces are third-party data and are not committed. Point the test at a
directory holding index.json and <run_slug>/<grid>.json bundles:

    GRIDPATH_TRACE_DIR=/path/to/data python -m pytest examples/gridpath/tests/test_replay_traces.py -q
    GRIDPATH_TRACE_DIR=/path/to/data python examples/gridpath/tests/test_replay_traces.py   # prints a report
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grid_env import Grid, GridEpisode, build_prompt, last_turn_summary  # noqa: E402

TRACE_DIR = os.environ.get("GRIDPATH_TRACE_DIR", "")


def _load():
    idx = json.load(open(os.path.join(TRACE_DIR, "index.json")))
    runs = {r["slug"]: r for r in idx["runs"]}
    return runs


def replay(trace_dir: str) -> dict:
    runs = _load()
    stats = {"prompts": 0, "prompt_mismatch": [], "calls": 0, "call_mismatch": [], "episodes": 0}
    for f in sorted(glob.glob(os.path.join(trace_dir, "*", "g*.json"))):
        slug = Path(f).parent.name
        run = runs[slug]
        grids = {g["id"]: g for g in run["grids"]}
        answers = {a["ep"]: a for a in run["answers"]}
        total = max(a["eturn"] for a in run["answers"])
        bundle = json.load(open(f))
        for key, ep in sorted(bundle.items()):
            a = answers[key]
            if a["end"] == "skipped_at_optimum":  # chain already at the optimum: turn not run, empty prompt
                continue
            g = grids[a["grid"]]
            grid = Grid(g["walls"])
            start = {tuple(p) for p in ep["start"]}
            shown = a["shown_len"]
            stats["episodes"] += 1
            # ---- prompt
            summary = None
            if a["eturn"] > 1:
                prev = answers[key[: -len("t00")] + f"t{a['eturn'] - 1:02d}"]
                summary = last_turn_summary(prev["best_len"], prev["shown_len"])
            # Some runs were extended after their first turns (e.g. 5 -> 15 turns), so the
            # "turn t of T" line states the T in force when that turn ran; take it from the trace.
            m = re.search(r"This is turn \d+ of (\d+)\.", ep["prompt"])
            stated_total = int(m.group(1)) if m else total
            prompt = build_prompt(grid, start, shown, turn=a["eturn"], total_turns=stated_total, last_summary=summary)
            stats["prompts"] += 1
            if prompt != ep["prompt"]:
                stats["prompt_mismatch"].append(key)
            # ---- tool calls
            env = GridEpisode(grid, start, shown, oracle_len=g["oracle_len"])
            for si, step in enumerate(ep["steps"]):
                for call in step["calls"]:
                    if call.get("result") is None:
                        continue
                    got = env.call(call["name"], call.get("args") or {})
                    stats["calls"] += 1
                    if got != call["result"]:
                        stats["call_mismatch"].append((f"{slug}/{key}", si, call["name"], call.get("args"), call["result"][:200], got[:200]))
    return stats


def test_replay_traces():
    import pytest

    if not TRACE_DIR or not os.path.exists(os.path.join(TRACE_DIR, "index.json")):
        pytest.skip("set GRIDPATH_TRACE_DIR to the reference trace directory")
    s = replay(TRACE_DIR)
    assert s["calls"] > 0
    assert not s["prompt_mismatch"], s["prompt_mismatch"][:5]
    assert not s["call_mismatch"], s["call_mismatch"][:5]


if __name__ == "__main__":
    s = replay(TRACE_DIR)
    print(f"episodes {s['episodes']}  prompts {s['prompts']} (mismatch {len(s['prompt_mismatch'])})  calls {s['calls']} (mismatch {len(s['call_mismatch'])})")
    for m in s["prompt_mismatch"][:5]:
        print("PROMPT MISMATCH", m)
    for m in s["call_mismatch"][:10]:
        print("CALL MISMATCH", m)
