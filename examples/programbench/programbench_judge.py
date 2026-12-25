"""Async LLM judge for the ACT exploration reward (memory-delta signal) on ProgramBench.

Mirrors examples/gridpath/gridpath_judge.py (4 equal-weighted dimensions, each 0..2,
explore_score = sum / 8 in [0, 1]).

NOTE: SYSTEM_PROMPT is intentionally left empty as a placeholder for the user to author.
Fill in SYSTEM_PROMPT before enabling exploration shaping (CODEBASE_ACT_EXPLORE_BETA > 0).
"""

from __future__ import annotations

import asyncio
import json
import os
import re

import requests

# TODO(user): Fill in the exploration judge SYSTEM_PROMPT rubric below.
# Expected JSON response schema:
# {
#   "brief_reason": "one short sentence",
#   "new_discoveries": int (0..2),
#   "error_correction": int (0..2),
#   "verification_targets": int (0..2),
#   "non_redundant_change": int (0..2)
# }
SYSTEM_PROMPT: str = ""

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
