"""Offline evaluation of a model on grid longest-path chains (sglang /generate).

A chain is T turns on one grid. Each turn is one tool-calling episode
(grid_env.GridEpisode) in a fresh context. Arms:

  independent  every turn starts from the grid's start path (resampling baseline)
  carry        each turn starts from the chain's longest valid path so far, with a
               one-line summary of the previous turn (the reference protocol)
  memory       carry + a running memory written after each turn (prompts.py; --write-prompt
               picks the WRITE prompt version). By default the ACT model writes it;
               --write-backend anthropic has Claude write it (--write-model, --write-effort;
               key from ANTHROPIC_API_KEY) while the ACT model still acts

Generation uses an append-only token context (as in codebase_adaption thinking
mode): the first prompt comes from the chat template with the tools, then the
model's own output ids, then hand-rendered ChatML for tool responses and nudges.
A turn ends when the submissions are used up, a longest path is submitted, the
context reaches --budget tokens, --max-calls tool calls are made, or the model
stops calling tools after --max-nudges nudges.

  python offline_eval.py run --data data/reference36.jsonl --arm carry --turns 15 --chains 3 \
      --url http://127.0.0.1:30000 --tokenizer /data/user_data/qixinx/Qwen3.5-4B --out RUN_DIR
  python offline_eval.py report RUN_DIR [RUN_DIR ...]
  python offline_eval.py run ... --mock          # scripted policy, no server/tokenizer (smoke test)
  python offline_eval.py write-replay RUN_DIR --write-prompt v4 --write-backend anthropic --samples 2 --out OUT.jsonl
                                                 # re-run WRITE on saved memory turns (no ACT)

Outputs in RUN_DIR: config_<arm>.json, episodes_<arm>.jsonl (one line per turn, appended
as turns finish; rerunning resumes; one file per arm so arms can run at once), transcripts/<arm>/<grid>_c<chain>_t<turn>.txt.gz.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import random
import statistics as st
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prompts  # noqa: E402
from grid_env import (  # noqa: E402
    TOOLS,
    Grid,
    GridEpisode,
    build_prompt,
    last_turn_summary,
    nudge_text,
    parse_tool_calls,
    path_order,
)

PARSE_ERROR = "error: could not parse this tool call. Use <tool_call><function=NAME><parameter=row>R</parameter><parameter=col>C</parameter></function></tool_call>."


# --------------------------------------------------------------------------- backends


class SglangBackend:
    def __init__(self, urls: list[str], tokenizer_path: str, temperature: float, top_p: float, top_k: int):
        from transformers import AutoTokenizer

        self.urls = [u.rstrip("/") for u in urls]
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.sampling = {"temperature": temperature, "top_p": top_p}
        if top_k > 0:
            self.sampling["top_k"] = top_k
        self._session = None

    async def session(self):
        import aiohttp

        if self._session is None:
            # no connection cap: aiohttp defaults to 100, which queues chains beyond the 100th
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3 * 3600), connector=aiohttp.TCPConnector(limit=0))
        return self._session

    def encode_chat(self, messages: list[dict], tools: list | None, thinking: bool) -> list[int]:
        kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
        if tools:
            kw["tools"] = tools
        text = self.tok.apply_chat_template(messages, **kw)
        return self.encode(text)

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self.tok(text, add_special_tokens=False)["input_ids"]]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    async def generate(self, ids: list[int], max_new: int, key: int) -> tuple[str, list[int], str]:
        url = self.urls[key % len(self.urls)] + "/generate"
        payload = {
            "input_ids": ids,
            "sampling_params": {**self.sampling, "max_new_tokens": int(max_new)},
            "return_logprob": True,
        }
        sess = await self.session()
        for attempt in range(6):
            try:
                async with sess.post(url, json=payload) as r:
                    r.raise_for_status()
                    out = await r.json()
                break
            except Exception as e:  # transient server errors: retry with backoff
                if attempt == 5:
                    raise
                print(f"[generate] retry {attempt + 1}: {type(e).__name__}: {e}", flush=True)
                await asyncio.sleep(5 * (attempt + 1))
        meta = out["meta_info"]
        lps = meta.get("output_token_logprobs") or []
        resp_ids = [int(x[1]) for x in lps]
        finish = (meta.get("finish_reason") or {}).get("type", "stop")
        text = out.get("text", "")
        if not resp_ids and text:
            resp_ids = self.encode(text)
        return text, resp_ids, finish

    async def close(self):
        if self._session is not None:
            await self._session.close()


class MockBackend:
    """Scripted random policy for smoke tests: ~4 chars per token, no server."""

    im_end = -1

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def encode_chat(self, messages, tools, thinking) -> list[int]:
        return self.encode("".join(m["content"] for m in messages) + ("<tools>" if tools else ""))

    def encode(self, text: str) -> list[int]:
        return [0] * max(1, len(text) // 4)

    def decode(self, ids: list[int]) -> str:
        return f"<{len(ids)} mock tokens>"

    async def generate(self, ids, max_new, key):
        await asyncio.sleep(0)
        r = self.rng.random()
        if r < 0.03:
            text = "I am done.</think>\n\nDone."
        elif r < 0.10:
            text = "think</think>\n\n<tool_call>\n<function=submit>\n</function>\n</tool_call>"
        elif r < 0.12 and max_new > 0:
            text = "### Grid Facts\n- mock fact\n\n### Attempts & Lessons\n- mock lesson"
        else:
            calls = []
            for _ in range(self.rng.randint(1, 3)):
                name = self.rng.choice(["toggle", "toggle", "getPath", "printGrid", "getCell"])
                if name in ("toggle", "getCell"):
                    calls.append(f"<tool_call>\n<function={name}>\n<parameter=row>\n{self.rng.randint(1, 10)}\n</parameter>\n<parameter=col>\n{self.rng.randint(1, 10)}\n</parameter>\n</function>\n</tool_call>")
                else:
                    calls.append(f"<tool_call>\n<function={name}>\n</function>\n</tool_call>")
            text = "thinking</think>\n\n" + "\n".join(calls)
        n = max(1, len(text) // 4)
        if n > max_new:
            return text[: max_new * 4], [0] * max_new, "length"
        return text, [0] * n, "stop"

    async def close(self):
        pass


class ClaudeWriter:
    """WRITE step through the Claude API (Anthropic SDK; key from ANTHROPIC_API_KEY).

    Same messages as the local writer (system + transcript + instruction). Claude Opus 5.5 always
    thinks (adaptive); --write-effort sets the depth. No refusal fallback, so every memory comes
    from the named model; a refusal keeps the old memory like a truncated write.
    """

    def __init__(self, model: str, effort: str, max_tokens: int):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.AsyncAnthropic(max_retries=8, timeout=1800.0)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    async def write(self, msgs: list[dict]) -> tuple[str, str, dict]:
        """Returns (visible text, finish, usage fields for the episode row)."""
        an = self.anthropic
        system = msgs[0]["content"]
        content = [{"type": "text", "text": m["content"]} for m in msgs[1:]]
        for attempt in range(6):  # on top of the SDK's own retries: ride out longer outages
            try:
                async with self.client.messages.stream(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system,
                    thinking={"type": "adaptive"},
                    output_config={"effort": self.effort},
                    messages=[{"role": "user", "content": content}],
                ) as stream:
                    msg = await stream.get_final_message()
                break
            except (an.RateLimitError, an.APIConnectionError) as e:
                err = e
            except an.APIStatusError as e:
                if e.status_code < 500:
                    raise
                err = e
            if attempt == 5:
                raise err
            print(f"[write] {type(err).__name__}; retry in {60 * (attempt + 1)}s", flush=True)
            await asyncio.sleep(60 * (attempt + 1))
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        finish = {"end_turn": "stop", "max_tokens": "length"}.get(msg.stop_reason, str(msg.stop_reason))
        usage = {"write_in_tokens": msg.usage.input_tokens, "write_out_tokens": msg.usage.output_tokens}
        return text, finish, usage

    async def close(self):
        await self.client.close()


# --------------------------------------------------------------------------- token context


class TokenCtx:
    """Append-only token context of one turn."""

    def __init__(self, be, prompt_ids: list[int]):
        self.be = be
        self.ids = list(prompt_ids)
        self.prompt_len = len(prompt_ids)
        self.gen_tokens = 0

    def add_model(self, resp_ids: list[int]) -> None:
        ids = list(resp_ids)
        if not ids or ids[-1] != self.be.im_end:
            ids.append(self.be.im_end)  # length-capped turn: close it as the template would
        self.ids.extend(ids)
        self.gen_tokens += len(resp_ids)

    def add_tool_responses(self, results: list[str]) -> None:
        text = "\n<|im_start|>user"
        text += "".join(f"\n<tool_response>\n{r}\n</tool_response>" for r in results)
        text += "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        self.ids.extend(self.be.encode(text))

    def add_user(self, content: str) -> None:
        text = f"\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        self.ids.extend(self.be.encode(text))


def split_think(text: str) -> tuple[str, str]:
    text = (text or "").replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        think, visible = text.split("</think>", 1)
        return think.strip(), visible.strip()
    return text.strip(), ""  # unclosed think block


# --------------------------------------------------------------------------- one turn


@dataclass
class TurnResult:
    episode: GridEpisode
    ctx_tokens: int
    gen_tokens: int
    steps: int
    nudges: int
    seconds: float
    transcript_text: str  # decoded full context (for the gz transcript)
    writer_transcript: str  # visible content + tool calls/results, no thinking (memory arm)


def _fmt_call(name: str, args: dict) -> str:
    if not name:
        return "(unparsed tool call)"
    inner = ", ".join(f"{k}={v}" for k, v in args.items() if k != "_raw")
    return f"{name}({inner})"


async def run_turn(be, a, rec: dict, start: set, shown_len: int, prompt: str, key: int) -> TurnResult:
    t0 = time.time()
    grid = Grid(rec["walls"])
    ep = GridEpisode(grid, start, shown_len, oracle_len=rec["oracle_len"], max_submits=a.max_submits, max_calls=a.max_calls,
                     implicit_submit=getattr(a, "implicit_submit", True))
    ctx = TokenCtx(be, be.encode_chat([{"role": "user", "content": prompt}], TOOLS, thinking=True))
    steps = nudges = 0
    wlog = [f"[user]\n{prompt}"]
    while not ep.done:
        remaining = a.budget - len(ctx.ids)
        if remaining < a.min_gen:
            ep.close("budget")
            break
        text, ids, finish = await be.generate(ctx.ids, remaining, key)
        ctx.add_model(ids)
        steps += 1
        _, visible = split_think(text)
        if finish == "length":
            if visible:
                wlog.append(f"[assistant]\n{visible}")
            ep.close("budget")
            break
        calls = parse_tool_calls(visible)
        shown_visible = visible.split("<tool_call>", 1)[0].strip()
        if shown_visible:
            wlog.append(f"[assistant]\n{shown_visible}")
        if not calls:
            if ep.submits_left > 0 and nudges < a.max_nudges:
                nudges += 1
                msg = nudge_text(ep.submits_left)
                ctx.add_user(msg)
                wlog.append(f"[user]\n{msg}")
                continue
            ep.close("stopped")
            break
        results = []
        for name, args in calls:
            res = ep.call(name, args) if name else PARSE_ERROR
            results.append(res)
            wlog.append(f"[tool] {_fmt_call(name, args)} -> {res}")
            if ep.done:
                break
        if ep.done:
            break
        if ep.n_calls >= a.max_calls:
            ep.close("call_limit")
            break
        ctx.add_tool_responses(results)
    return TurnResult(
        episode=ep,
        ctx_tokens=len(ctx.ids),
        gen_tokens=ctx.gen_tokens,
        steps=steps,
        nudges=nudges,
        seconds=time.time() - t0,
        transcript_text=be.decode(ctx.ids),
        writer_transcript="\n\n".join(wlog),
    )


async def write_memory(be, a, previous: str, transcript: str, key: int, writer: ClaudeWriter | None = None) -> tuple[str, int, str, dict]:
    """WRITE step: returns (new memory, generated tokens, finish, extra row fields)."""
    # optional (--write-transcript-chars > 0): trim the middle of an over-long transcript
    max_chars = a.write_transcript_chars
    if max_chars and len(transcript) > max_chars:  # 0 = full transcript (as codebase_adaption)
        half = max_chars // 2
        transcript = transcript[:half] + "\n\n[... middle of the transcript omitted ...]\n\n" + transcript[-half:]
    msgs = prompts.build_write_messages(previous, transcript, version=a.write_prompt)
    if writer is not None:
        visible, finish, extra = await writer.write(msgs)
        n_out = extra["write_out_tokens"]
    else:
        ids = be.encode_chat(msgs, None, thinking=a.write_thinking)
        text, out_ids, finish = await be.generate(ids, a.write_max_tokens, key)
        _, visible = split_think(text) if a.write_thinking else ("", text.replace("<|im_end|>", "").strip())
        if "</think>" in visible:
            visible = visible.split("</think>", 1)[1].strip()
        n_out, extra = len(out_ids), {}
    if finish == "length" or (writer is not None and finish != "stop") or not visible:
        return previous, n_out, finish, extra  # keep the old memory if the write failed (or was refused)
    return visible, n_out, finish, extra


# --------------------------------------------------------------------------- chains


def load_grids(a) -> list[dict]:
    recs = [json.loads(line) for line in open(a.data) if line.strip()]
    if a.ids:
        keep = set(a.ids.split(","))
        recs = [r for r in recs if r["id"] in keep]  # grid ids only: reference pair names reuse grid ids
    if a.kinds:
        kinds = set(a.kinds.split(","))
        recs = [r for r in recs if r["kind"] in kinds]
    if a.limit:
        recs = recs[: a.limit]
    return recs


def load_done(path: Path) -> dict[tuple, dict]:
    done = {}
    if path.exists():
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                done[(r["arm"], r["grid"], r["chain"], r["turn"])] = r
    return done


async def run_chain(be, a, rec: dict, chain: int, done: dict, out_fh, lock: asyncio.Lock, tdir: Path, key: int | None = None, writer: ClaudeWriter | None = None):
    grid = Grid(rec["walls"])
    start0 = {tuple(v) for v in rec["start"]}
    best_len, best_path = rec["len0"], start0
    prev = None  # (best_valid, shown_len) of the previous turn
    memory = ""
    if key is None:  # server routing key: every request of a chain goes to the same server
        key = zlib.crc32(f"{rec['id']}|{chain}".encode())
    for turn in range(1, a.turns + 1):
        k = (a.arm, rec["id"], chain, turn)
        if k in done:  # resume: restore chain state from the finished turn
            r = done[k]
            best_len = r["chain_best_len"]
            best_path = {tuple(v) for v in r["chain_best_path"]}
            prev = (r["best_len"], r["shown_len"])
            memory = r.get("memory_after", "")
            continue
        if a.arm != "independent" and best_len >= rec["oracle_len"]:
            break  # chain already at the optimum: remaining turns are skipped
        if a.arm == "independent":
            start, shown, prompt = start0, rec["len0"], build_prompt(grid, start0, rec["len0"], max_submits=a.max_submits)
        else:
            start, shown = best_path, best_len
            summary = last_turn_summary(*prev) if prev else None
            prompt = build_prompt(grid, best_path, best_len, turn=turn, total_turns=a.turns, last_summary=summary, max_submits=a.max_submits)
            if a.arm == "memory":
                prompt = prompts.act_prompt_with_memory(memory, prompt)
        res = await run_turn(be, a, rec, start, shown, prompt, key)
        ep = res.episode
        if ep.best_len is not None and ep.best_len > best_len:
            best_len, best_path = ep.best_len, ep.best_path
        memory_before = memory
        write = {}
        if a.arm == "memory":
            t0 = time.time()
            memory, wtok, wfin, wextra = await write_memory(be, a, memory, res.writer_transcript, key, writer)
            write = {"write_tokens": wtok, "write_finish": wfin, "write_seconds": round(time.time() - t0, 1), **wextra}
        prev = (ep.best_len, shown)
        name = f"{rec['id']}_c{chain:02d}_t{turn:02d}"
        tpath = tdir / f"{name}.txt.gz"
        with gzip.open(tpath, "wt") as fh:
            fh.write(res.transcript_text)
        if a.arm == "memory":  # the WRITE input (no thinking), so WRITE prompts can be compared on the same turns
            with gzip.open(tdir / f"{name}.writer.txt.gz", "wt") as fh:
                fh.write(res.writer_transcript)
        row = {
            "arm": a.arm,
            "grid": rec["id"],
            "pair": rec["pair"],
            "kind": rec["kind"],
            "chain": chain,
            "turn": turn,
            "len0": rec["len0"],
            "oracle_len": rec["oracle_len"],
            **ep.summary(),
            "chain_best_len": best_len,
            "chain_best_path": [list(v) for v in (path_order(grid, best_path) or sorted(best_path))],
            "ctx_tokens": res.ctx_tokens,
            "gen_tokens": res.gen_tokens,
            "steps": res.steps,
            "nudges": res.nudges,
            "seconds": round(res.seconds, 1),
            "transcript": str(tpath),
        }
        if a.arm == "memory":
            row.update({"memory_before": memory_before, "memory_after": memory, **write})
        async with lock:
            out_fh.write(json.dumps(row) + "\n")
            out_fh.flush()
        print(f"[{a.arm}] {name} shown {shown} best {ep.best_len} end {ep.end} calls {ep.n_calls} ctx {res.ctx_tokens} chain_best {best_len}/{rec['oracle_len']} {res.seconds:.0f}s", flush=True)


async def cmd_run_async(a) -> None:
    out = Path(a.out)
    tdir = out / "transcripts" / a.arm
    tdir.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(a).items() if k != "func"}
    (out / f"config_{a.arm}.json").write_text(json.dumps(cfg, indent=1))
    recs = load_grids(a)
    epath = out / f"episodes_{a.arm}.jsonl"
    done = load_done(epath)
    be = MockBackend(a.seed) if a.mock else SglangBackend(a.url.split(","), a.tokenizer, a.temperature, a.top_p, a.top_k)
    writer = ClaudeWriter(a.write_model, a.write_effort, a.write_max_tokens) if a.arm == "memory" and a.write_backend == "anthropic" else None
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    t0 = time.time()

    async def guarded(rec, c, key):
        async with sem:
            await run_chain(be, a, rec, c, done, fh, lock, tdir, key=key, writer=writer)

    jobs = [(r, c) for r in recs for c in range(a.chains)]
    with open(epath, "a") as fh:  # chains are spread round-robin over the servers
        await asyncio.gather(*(guarded(r, c, i) for i, (r, c) in enumerate(jobs)))
    await be.close()
    if writer is not None:
        await writer.close()
    print(f"[run] {a.arm}: {len(recs)} grids x {a.chains} chains x {a.turns} turns in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- report


def _ci(xs: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float] | None:
    if not xs:
        return None
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    bs = sorted(sum(xs[rng.randrange(len(xs))] for _ in xs) / len(xs) for _ in range(n_boot))
    return m, bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]


def report(rows: list[dict], turns_shown: list[int] | None = None) -> str:
    """Chain best after each turn, per arm and start kind; CIs bootstrap over grids."""
    out = []
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["kind"]), []).append(r)
    for (arm, kind), rs in sorted(by.items()):
        chains = {}
        for r in rs:
            chains.setdefault((r["grid"], r["chain"]), {})[r["turn"]] = r
        T = max(r["turn"] for r in rs)
        meta = {r["grid"]: (r["len0"], r["oracle_len"]) for r in rs}
        out.append(f"\n== arm={arm} kind={kind}  grids={len(meta)} chains={len(chains)}")
        out.append(f"{'turn':>4} {'chains':>7} {'longer':>14} {'gain':>16} {'%max gain':>16} {'beat given':>14}")
        for t in range(1, T + 1):
            per_grid = {}
            n_ch = 0
            for (g, _c), tt in chains.items():
                l0, ol = meta[g]
                hist = [tt[i] for i in sorted(tt) if i <= t]
                if not hist:
                    continue
                last = hist[-1]
                at_opt = last["chain_best_len"] >= ol
                if last["turn"] < t and not at_opt and arm != "independent":
                    continue  # turn t not finished yet for this chain
                if arm == "independent":
                    if len(hist) < t:
                        continue
                    b = max([l0] + [h["best_len"] or 0 for h in hist])
                else:
                    b = last["chain_best_len"]
                n_ch += 1
                beat = None
                if t in tt:
                    beat = float((tt[t]["best_len"] or 0) > tt[t]["shown_len"])
                per_grid.setdefault(g, []).append((b, beat))
            if not per_grid:
                continue
            longer, gain, room, beat = [], [], [], []
            for g, vals in per_grid.items():
                l0, ol = meta[g]
                bs = [v[0] for v in vals]
                longer.append(st.mean(float(b > l0) for b in bs))
                gain.append(st.mean(b - l0 for b in bs))
                room.append(st.mean((b - l0) / max(1, ol - l0) for b in bs))
                bt = [v[1] for v in vals if v[1] is not None]
                if bt:
                    beat.append(st.mean(bt))

            def f(v, pct=False, sign=False):
                if v is None:
                    return "-"
                if pct:
                    return f"{100 * v[0]:3.0f}% [{100 * v[1]:3.0f},{100 * v[2]:3.0f}]"
                return f"{'+' if sign else ''}{v[0]:.1f} [{v[1]:.1f},{v[2]:.1f}]"

            if turns_shown and t not in turns_shown:
                continue
            out.append(f"{t:>4} {n_ch:>7} {f(_ci(longer), pct=True):>14} {f(_ci(gain), sign=True):>16} {f(_ci(room), pct=True):>16} {f(_ci(beat), pct=True):>14}")
        ends = {}
        for r in rs:
            ends[r["end"]] = ends.get(r["end"], 0) + 1
        out.append(
            f"   turns run {len(rs)} | mean ctx tokens {st.mean(r['ctx_tokens'] for r in rs) / 1000:.0f}k | "
            f"mean gen tokens {st.mean(r['gen_tokens'] for r in rs) / 1000:.0f}k | mean calls "
            f"{st.mean(r['n_calls'] for r in rs):.0f} | any valid "
            f"{100 * st.mean(float(r['best_len'] is not None) for r in rs):.0f}% | ends {ends}"
        )
    return "\n".join(out)


async def cmd_write_replay_async(a) -> None:
    """Re-run the WRITE step on saved memory turns (same transcript and previous memory) with another WRITE
    prompt or writer, without re-running ACT; one output row per (turn, sample)."""
    run = Path(a.run_dir)
    rows = [json.loads(line) for line in open(run / "episodes_memory.jsonl") if line.strip()]
    if a.turns:
        keep_t = {int(t) for t in a.turns.split(",")}
        rows = [r for r in rows if r["turn"] in keep_t]
    if a.ids:
        keep_g = set(a.ids.split(","))
        rows = [r for r in rows if r["grid"] in keep_g]
    writer = ClaudeWriter(a.write_model, a.write_effort, a.write_max_tokens) if a.write_backend == "anthropic" else None
    be = None if writer else SglangBackend(a.url.split(","), a.tokenizer, a.temperature, a.top_p, a.top_k)
    sem = asyncio.Semaphore(a.concurrency)
    copy = ("grid", "pair", "kind", "chain", "turn", "len0", "oracle_len", "shown_len", "best_len", "chain_best_len", "chain_best_path", "memory_before")

    async def one(r: dict, s: int) -> dict:
        transcript = gzip.open(r["transcript"].replace(".txt.gz", ".writer.txt.gz"), "rt").read()
        key = zlib.crc32(f"{r['grid']}|{r['chain']}|{s}".encode())
        async with sem:
            mem, n_out, finish, extra = await write_memory(be, a, r.get("memory_before", ""), transcript, key, writer)
        print(f"[replay] {r['grid']} c{r['chain']} t{r['turn']} s{s} {finish} {n_out} tokens", flush=True)
        return {**{k: r.get(k) for k in copy}, "sample": s, "source_run": str(run), "write_prompt": a.write_prompt, "write_backend": a.write_backend, "memory_after": mem, "write_finish": finish, "write_tokens": n_out, **extra}

    out = await asyncio.gather(*(one(r, s) for r in rows for s in range(a.samples)))
    with open(a.out, "w") as fh:
        for x in out:
            fh.write(json.dumps(x) + "\n")
    if writer is not None:
        await writer.close()
    if be is not None:
        await be.close()
    print(f"[replay] {len(out)} writes -> {a.out}")


def cmd_report(a) -> None:
    rows = []
    for d in a.run_dirs:
        for p in sorted(Path(d).glob("episodes*.jsonl")):
            rows += [json.loads(line) for line in open(p) if line.strip()]
    turns = [int(x) for x in a.turns.split(",")] if a.turns else None
    print(report(rows, turns))


# --------------------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--arm", choices=["independent", "carry", "memory"], required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--url", default="http://127.0.0.1:30000", help="comma-separated sglang base URLs")
    r.add_argument("--tokenizer", default="/data/user_data/qixinx/Qwen3.5-4B")
    r.add_argument("--turns", type=int, default=15)
    r.add_argument("--chains", type=int, default=3)
    r.add_argument("--ids", default="", help="comma-separated grid ids")
    r.add_argument("--kinds", default="", help="adversarial,constructive")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--budget", type=int, default=65536, help="context tokens per turn")
    r.add_argument("--min-gen", type=int, default=256, help="end the turn when fewer tokens than this remain")
    r.add_argument("--max-calls", type=int, default=400)
    r.add_argument("--max-submits", type=int, default=4)
    r.add_argument("--implicit-submit", action=argparse.BooleanOptionalAction, default=True, help="auto-submit at end if zero explicit submits")
    r.add_argument("--max-nudges", type=int, default=5)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--top-k", type=int, default=-1)
    r.add_argument("--concurrency", type=int, default=256, help="chains run at once")
    add_write_args(r)
    r.add_argument("--mock", action="store_true", help="scripted policy, no server (smoke test)")
    r.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("report")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--turns", default="", help="comma-separated turns to show (default all)")
    w = sub.add_parser("write-replay", help="re-run WRITE on saved memory turns with another prompt/writer")
    w.add_argument("run_dir", help="directory with episodes_memory.jsonl and transcripts/memory/*.writer.txt.gz")
    w.add_argument("--out", required=True, help="output jsonl, one row per (turn, sample)")
    w.add_argument("--turns", default="1", help="comma-separated turns to replay ('' = all)")
    w.add_argument("--ids", default="", help="comma-separated grid ids ('' = all)")
    w.add_argument("--samples", type=int, default=1, help="WRITE samples per turn")
    w.add_argument("--url", default="http://127.0.0.1:30000", help="sglang URLs for --write-backend sglang")
    w.add_argument("--tokenizer", default="/data/user_data/qixinx/Qwen3.5-4B")
    w.add_argument("--temperature", type=float, default=1.0)
    w.add_argument("--top-p", type=float, default=1.0)
    w.add_argument("--top-k", type=int, default=-1)
    w.add_argument("--concurrency", type=int, default=32)
    add_write_args(w)
    a = ap.parse_args()
    if a.cmd == "run":
        asyncio.run(cmd_run_async(a))
    elif a.cmd == "write-replay":
        asyncio.run(cmd_write_replay_async(a))
    else:
        cmd_report(a)


def add_write_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--write-max-tokens", type=int, default=16384, help="WRITE output tokens (thinking + memory)")
    p.add_argument("--write-thinking", action=argparse.BooleanOptionalAction, default=True, help="thinking mode for WRITE (ACT always thinks)")
    p.add_argument("--write-transcript-chars", type=int, default=0, help="trim the middle of longer WRITE transcripts; 0 = full transcript (runs before 2026-11-23 used 60000)")
    p.add_argument("--write-prompt", choices=sorted(prompts.WRITE_INSTRUCTIONS), default="v1", help="WRITE prompt version (prompts.py)")
    p.add_argument("--write-backend", choices=["sglang", "anthropic"], default="sglang", help="who writes the memory: the ACT model on sglang, or Claude via the API")
    p.add_argument("--write-model", default="claude-opus-5-5", help="Claude model for --write-backend anthropic")
    p.add_argument("--write-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"], help="Claude effort for --write-backend anthropic")


if __name__ == "__main__":
    main()
