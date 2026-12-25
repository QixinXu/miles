"""Async LLM judge for the ACT exploration reward (memory-delta signal) on ProgramBench.

Mirrors examples/codebase_adaption/codebase_judge.py and examples/gridpath/gridpath_judge.py
(4 equal-weighted dimensions, each 0..2, explore_score = sum / 8 in [0, 1]).
"""

from __future__ import annotations

import asyncio
import json
import os
import re

import requests

SYSTEM_PROMPT: str = """You are judging whether the agent's latest attempt on a cleanroom program-recreation task led to meaningful learning progress about the target program.

The task: given an execute-only reference binary (`./executable`) and bundled docs in an offline container, the agent probes `./executable` through its CLI/I/O interface and builds an independent reimplementation with `./compile.sh`. The agent attempts the SAME program over several turns, each starting from the highest-scoring workspace so far with only aggregate hidden-test feedback (compile status and scalar pass rate, no hidden test cases).

You will be given:
1. The previous memory before one attempt.
2. The updated memory after that attempt.

The memory is the agent's only carry-over of learned knowledge between attempts: in later turns it works on the same program again with nothing but this text and the current best workspace as prior knowledge.

Do NOT judge writing style or verbosity.
Do NOT reward a longer memory unless it adds substantive new knowledge (e.g., dumping source code or raw logs without distilling behavioral facts).
Do NOT reward restating the previous memory in different words.
Do NOT reward generic advice such as "test edge cases" or "verify ./compile.sh" unless tied to a concrete CLI flag, I/O format, failure mode, or discrepancy observed on this program.
Do NOT require the update to be correct with respect to ground truth; judge only whether the updated memory shows useful learning progress compared with the previous memory.
Do NOT give top scores for facts that only log what the latest attempt edited or what scalar score it got. Recording the latest attempt is baseline behavior; top scores are reserved for behavioral discoveries or discrepancy diagnoses that help raise the hidden-test pass rate in later turns.
PENALIZE (score 0 on non_redundant_change and new_discoveries) updates that discard most of the previous memory's distinct knowledge and replace it with notes about only the latest attempt, unless the discarded content was itself redundant.

Reward updates that:
- add new discoveries about `./executable`'s observable specification (flags, I/O formats, exit codes, edge cases, error handling, build constraints) or concrete probing/debugging findings;
- correct previous wrong, uncertain, or overconfident beliefs about `./executable`, the build setup, or why hidden tests failed;
- create concrete, checkable leads for later attempts (a specific flag/input to probe against `./executable`, a named discrepancy to fix, or a concrete differential check);
- differ from the previous memory in a meaningful, non-redundant way while keeping still-useful prior knowledge.

Score the update on four dimensions, each from 0 to 2:

1. new_discoveries:
0 = no new knowledge about the target program or build environment
1 = new facts specific only to the attempt just finished (files edited, compile result, scalar score) - the default for any completed attempt
2 = new knowledge reusable in LATER turns: concrete behavioral specs discovered by probing `./executable` or docs (flags, I/O formats, exit codes, edge cases), or the root cause of a build/parity gap

2. error_correction:
0 = no correction
1 = clarifies or weakly revises a prior belief
2 = clearly corrects a previous mistaken assumption about `./executable`, the build setup, or failure cause, or resolves important uncertainty

3. verification_targets:
0 = no new lead for later attempts
1 = vague lead, or a lead only restating what the latest attempt already tried
2 = concrete, untested lead for a LATER attempt (e.g. a specific flag/input class to probe against `./executable`, a named discrepancy to fix, or a specific differential check to run)

4. non_redundant_change:
0 = mostly redundant or cosmetic, OR wiped previous distinct knowledge to describe only the latest attempt
1 = some meaningful change with prior knowledge kept
2 = substantially different in a useful way while retaining still-useful prior knowledge

Return only valid JSON:
{
  "brief_reason": "one short sentence",
  "new_discoveries": int,
  "error_correction": int,
  "verification_targets": int,
  "non_redundant_change": int
}
"""

_DIMS = ("new_discoveries", "error_correction", "verification_targets", "non_redundant_change")

_SEM: asyncio.Semaphore | None = None
_CACHE: dict[int, dict] = {}
_CACHE_MAX = 4096


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def judge_prompt_configured() -> bool:
    """Return True once the user has filled in SYSTEM_PROMPT."""
    return bool(SYSTEM_PROMPT.strip())


def judge_cfg() -> dict:
    return {
        "api_key": _env("PB_JUDGE_API_KEY") or _env("OPENAI_API_KEY"),
        "api_base": _env("PB_JUDGE_API_BASE", "https://api.openai.com/v1"),
        "model": _env("PB_JUDGE_MODEL", "gpt-5.1"),
        "timeout": float(_env("PB_JUDGE_TIMEOUT", "60")),
        "concurrency": max(1, int(_env("PB_JUDGE_CONCURRENCY", "64"))),
    }


def _sem(concurrency: int) -> asyncio.Semaphore:
    global _SEM
    if _SEM is None:
        _SEM = asyncio.Semaphore(concurrency)
    return _SEM


def _build_user_prompt(prev: str, cur: str) -> str:
    p = (prev or "").strip() or "(empty memory before the first attempt)"
    c = (cur or "").strip() or "(empty updated memory)"
    return f"Previous memory M_(k-1):\n{p}\n\nUpdated memory M_k:\n{c}\n"


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"```$", "", re.sub(r"^```(?:json)?", "", text.strip()).strip()).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError(f"could not parse JSON from response: {text[:200]}")


def _judge_result(parsed: dict) -> dict:
    dims = {k: max(0, min(2, int(parsed.get(k, 0)))) for k in _DIMS}
    return {
        **dims,
        "explore_score": sum(dims.values()) / 8.0,
        "brief_reason": str(parsed.get("brief_reason", ""))[:300],
    }


def _post_once(cfg: dict, prev: str, cur: str) -> dict:
    payload = {
        "model": cfg["model"],
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(prev, cur)},
        ],
    }
    if cfg["model"].startswith(("gpt-5", "o1", "o3", "o4")):
        payload["max_completion_tokens"] = 2048
        payload["reasoning_effort"] = _env("PB_JUDGE_REASONING_EFFORT", "none")
    else:
        payload["temperature"] = 0.0
        payload["max_tokens"] = 512
    resp = requests.post(
        cfg["api_base"].rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        json=payload,
        timeout=cfg["timeout"],
    )
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"]
    return _judge_result(_extract_json(raw))


def _describe_failure(exc: Exception) -> str:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    body = ""
    if status is not None:
        try:
            body = f" body={exc.response.text[:120]!r}"
        except Exception:
            pass
    return f"{type(exc).__name__}: {exc}" + (f" (HTTP {status}{body})" if status is not None else "")


async def judge_explore(prev: str, cur: str) -> dict | None:
    """Judge the memory delta prev->cur.

    Raises NotImplementedError immediately if SYSTEM_PROMPT is empty so training does not
    silently run with an unconfigured judge. Any runtime API/network/parse error degrades
    gracefully to None so training never crashes.
    """
    if not judge_prompt_configured():
        raise NotImplementedError(
            "ProgramBench exploration judge SYSTEM_PROMPT is empty. "
            "Fill in SYSTEM_PROMPT in examples/programbench/programbench_judge.py "
            "or disable exploration shaping by setting CODEBASE_ACT_EXPLORE_BETA=0."
        )
    cfg = judge_cfg()
    if not cfg["api_key"]:
        print("[programbench_judge] WARNING no API key (PB_JUDGE_API_KEY/OPENAI_API_KEY) -> None", flush=True)
        return None
    key = hash((prev or "", cur or ""))
    if key in _CACHE:
        return _CACHE[key]
    async with _sem(cfg["concurrency"]):
        for attempt in range(2):
            try:
                res = await asyncio.to_thread(_post_once, cfg, prev or "", cur or "")
                if len(_CACHE) >= _CACHE_MAX:
                    _CACHE.clear()
                _CACHE[key] = res
                return res
            except Exception as exc:
                print(
                    f"[programbench_judge] attempt {attempt + 1}/2 failed: {_describe_failure(exc)}",
                    flush=True,
                )
                if attempt == 1:
                    return None
                await asyncio.sleep(1.0)
    return None
