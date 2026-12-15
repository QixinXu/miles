"""Unit tests for grid_env and the offline_eval chain logic (no server, no ortools).

python -m pytest examples/gridpath/tests/test_grid_env.py -q
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import offline_eval as oe  # noqa: E402
from grid_env import Grid, GridEpisode, check_path, parse_tool_calls, walk_text  # noqa: E402

REF = HERE / "data" / "reference36.jsonl"


def _recs():
    return [json.loads(line) for line in open(REF)]


def test_reference_paths_valid():
    for r in _recs():
        g = Grid(r["walls"])
        for key, L in (("start", r["len0"]), ("oracle", r["oracle_len"])):
            res = check_path(g, {tuple(v) for v in r[key]})
            assert res.valid and res.length == L, (r["id"], key, res)
        assert "Reaches G in" in walk_text(g, {tuple(v) for v in r["start"]})


def _toggles_to(start, target):
    s, t = {tuple(v) for v in start}, {tuple(v) for v in target}
    return sorted(s ^ t)


def test_episode_reaches_optimum():
    r = _recs()[0]
    g = Grid(r["walls"])
    ep = GridEpisode(g, {tuple(v) for v in r["start"]}, r["len0"], oracle_len=r["oracle_len"])
    for v in _toggles_to(r["start"], r["oracle"]):
        ep.call("toggle", {"row": v[0] + 1, "col": v[1] + 1})
    msg = ep.call("submit", {})
    assert msg == f"a valid path of length {r['oracle_len']}. That is a longest possible path on this grid, so the episode is over."
    assert ep.done and ep.end == "optimum" and ep.best_len == r["oracle_len"] and ep.longer


def test_submissions_and_implicit():
    r = _recs()[0]
    g = Grid(r["walls"])
    ep = GridEpisode(g, {tuple(v) for v in r["start"]}, r["len0"])
    for _ in range(4):
        msg = ep.call("submit", {})
    assert msg.endswith("Submissions left: 0. The episode is over.") and ep.end == "submits_used"
    assert ep.call("toggle", {"row": 1, "col": 1}) == "error: the episode is over"
    ep2 = GridEpisode(g, {tuple(v) for v in r["start"]}, r["len0"])
    ep2.close("budget")
    assert ep2.end == "budget" and len(ep2.submissions) == 1 and ep2.submissions[0].implicit
    ep3 = GridEpisode(g, {tuple(v) for v in r["start"]}, r["len0"])
    ep3.call("submit", {})
    ep3.close("budget")
    assert len(ep3.submissions) == 1 and not ep3.submissions[0].implicit


def test_parse_tool_calls():
    text = "Let me add a detour.\n\n<tool_call>\n<function=toggle>\n<parameter=row>\n3\n</parameter>\n<parameter=col>\n4\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=submit>\n</function>\n</tool_call>"
    assert parse_tool_calls(text) == [("toggle", {"row": 3, "col": 4}), ("submit", {})]
    assert parse_tool_calls("no calls here") == []


class OracleMock(oe.MockBackend):
    """Turn 1 rewrites the path into the oracle path and submits."""

    def __init__(self, rec):
        super().__init__(0)
        self.rec = rec
        self.sent = set()

    async def generate(self, ids, max_new, key):
        if key not in self.sent:
            self.sent.add(key)
            calls = [f"<tool_call>\n<function=toggle>\n<parameter=row>\n{v[0] + 1}\n</parameter>\n<parameter=col>\n{v[1] + 1}\n</parameter>\n</function>\n</tool_call>" for v in _toggles_to(self.rec["start"], self.rec["oracle"])]
            text = "plan</think>\n\n" + "\n".join(calls) + "\n<tool_call>\n<function=submit>\n</function>\n</tool_call>"
            return text, [0] * 10, "stop"
        return "nothing</think>\n\nI stop.", [0] * 3, "stop"


def _args(**kw):
    base = dict(
        arm="carry",
        turns=3,
        chains=1,
        budget=200000,
        min_gen=16,
        max_calls=400,
        max_submits=4,
        max_nudges=1,
        write_max_tokens=256,
        write_thinking=False,
        write_transcript_chars=60000,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _run(arm, rec, tmp):
    a = _args(arm=arm)
    out = Path(tmp) / arm
    (out / "t").mkdir(parents=True)
    be = OracleMock(rec)

    async def go():
        with open(out / "episodes.jsonl", "a") as fh:
            await oe.run_chain(be, a, rec, 0, oe.load_done(out / "episodes.jsonl"), fh, asyncio.Lock(), out / "t")

    asyncio.run(go())
    return [json.loads(line) for line in open(out / "episodes.jsonl")]


def test_chain_carry_stops_at_optimum_and_independent_continues():
    rec = _recs()[0]
    with tempfile.TemporaryDirectory() as tmp:
        rows = _run("carry", rec, tmp)
        assert [r["turn"] for r in rows] == [1]
        assert rows[0]["end"] == "optimum" and rows[0]["chain_best_len"] == rec["oracle_len"]
        rows = _run("independent", rec, tmp)
        assert [r["turn"] for r in rows] == [1, 2, 3]
        assert rows[0]["best_len"] == rec["oracle_len"]
        assert rows[1]["shown_len"] == rec["len0"]  # every turn restarts from the start path
        assert rows[1]["end"] in ("stopped", "budget")


def test_resume_skips_finished_turns():
    rec = _recs()[1]
    with tempfile.TemporaryDirectory() as tmp:
        rows = _run("independent", rec, tmp)
        n = len(rows)
        a = _args(arm="independent")
        out = Path(tmp) / "independent"
        be = OracleMock(rec)

        async def again():
            with open(out / "episodes.jsonl", "a") as fh:
                await oe.run_chain(be, a, rec, 0, oe.load_done(out / "episodes.jsonl"), fh, asyncio.Lock(), out / "t")

        asyncio.run(again())
        assert len(open(out / "episodes.jsonl").readlines()) == n
