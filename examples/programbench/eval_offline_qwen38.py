#!/usr/bin/env python3
"""Offline Protocol B evaluator for ProgramBench / ProgramLab (Qwen3.8-27B on SGLang).

Mirrors `examples/programbench/programbench_rollout.py` with:
  - Native Qwen3.8/3.5 ChatML tool-calling (`<tool_call><function=bash>...` + `<tool_response>`).
  - Exact append-only token buffer pinned per task to one SGLang server for RadixAttention prefix caching.
  - Optional unlimited steps (`--max-steps 0`, stopping only on explicit submit or context token budget).
  - Per-task checkpointing + resumability + live summary.json updates.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import httpx
import transformers

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.programbench import pb_env as PBE
from examples.programbench import prompts as PBP


def _split_think(text: str) -> tuple[str, str]:
    raw = text or ""
    if "</think>" in raw:
        think, visible = raw.split("</think>", 1)
        return think.strip(), visible.strip()
    if "<think>" in raw:
        return raw.split("<think>", 1)[1].strip(), ""
    return "", raw.strip()


def _strip_special(text: str) -> str:
    return (text or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


class _SGLangClient:
    def __init__(
        self,
        tokenizer,
        client: httpx.AsyncClient,
        base_url: str,
        sampling: dict[str, Any],
        max_model_len: int = 147456,
    ):
        self.tok = tokenizer
        self.client = client
        self.url = f"{base_url.rstrip('/')}/generate"
        self.sampling = dict(sampling)
        self.max_model_len = int(max_model_len)
        self.im_end = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))

    def encode_chat(
        self,
        messages: list[dict[str, str]],
        *,
        tools: list | None,
        thinking: bool,
        reasoning_effort: str | None = None,
    ) -> list[int]:
        kw: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": thinking,
        }
        if tools:
            kw["tools"] = tools
        if reasoning_effort:
            kw["reasoning_effort"] = reasoning_effort
        try:
            text = self.tok.apply_chat_template(messages, **kw)
        except TypeError:
            kw.pop("reasoning_effort", None)
            try:
                text = self.tok.apply_chat_template(messages, **kw)
            except TypeError:
                kw.pop("enable_thinking", None)
                kw.pop("tools", None)
                text = self.tok.apply_chat_template(messages, **kw)
        return self.encode(text)

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self.tok(text, add_special_tokens=False)["input_ids"]]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    async def generate(self, ids: list[int], max_new: int) -> tuple[str, list[int], str]:
        eff_max_new = max(1, min(int(max_new), self.max_model_len - len(ids) - 16))
        payload = {
            "input_ids": list(ids),
            "sampling_params": {**self.sampling, "max_new_tokens": eff_max_new},
            "return_logprob": True,
        }
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = await self.client.post(self.url, json=payload, timeout=3600.0)
                resp.raise_for_status()
                out = resp.json()
                meta = out.get("meta_info") or {}
                finish = (meta.get("finish_reason") or {}).get("type", "stop")
                text = out.get("text", "")
                pairs = meta.get("output_token_logprobs") or []
                resp_ids = [int(x[1]) for x in pairs]
                if not resp_ids and text:
                    resp_ids = self.encode(text)
                return text, resp_ids, finish
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"SGLang generate failed after retries ({self.url}): {last_exc}")


class _ActTokenCtx:
    """Append-only token buffer matching Qwen3.8/3.5 ChatML tool-use template."""

    def __init__(self, be: _SGLangClient, prompt_ids: list[int], *, thinking: bool = True, use_tools: bool = True):
        self.be = be
        self.ids: list[int] = list(prompt_ids)
        self.prompt_len = len(prompt_ids)
        self.thinking = thinking
        self.use_tools = use_tools

    def add_model(self, resp_ids: list[int]) -> None:
        ids = [int(t) for t in resp_ids]
        if not ids or ids[-1] != self.be.im_end:
            ids.append(self.be.im_end)
        self.ids.extend(ids)

    def add_tool_response(self, obs: str) -> None:
        suffix = "<|im_start|>assistant\n<think>\n" if self.thinking else "<|im_start|>assistant\n"
        if self.use_tools:
            text = f"\n<|im_start|>user\n<tool_response>\n{obs}\n</tool_response><|im_end|>\n{suffix}"
        else:
            text = f"\n<|im_start|>user\n{obs}<|im_end|>\n{suffix}"
        self.ids.extend(self.be.encode(text))

    def add_user(self, content: str) -> None:
        suffix = "<|im_start|>assistant\n<think>\n" if self.thinking else "<|im_start|>assistant\n"
        text = f"\n<|im_start|>user\n{content}<|im_end|>\n{suffix}"
        self.ids.extend(self.be.encode(text))


async def _run_act_episode(
    be: _SGLangClient,
    args: argparse.Namespace,
    ws: PBE.ProgramBenchWorkspace,
    initial_user_prompt: str,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": PBP.ACT_SYSTEM_TEMPLATE},
        {"role": "user", "content": initial_user_prompt},
    ]
    tools = PBE.BASH_TOOL_SCHEMA if args.use_tools else None
    prompt_ids = be.encode_chat(
        messages,
        tools=tools,
        thinking=args.act_thinking,
        reasoning_effort=args.reasoning_effort or None,
    )
    ctx = _ActTokenCtx(be, prompt_ids, thinking=args.act_thinking, use_tools=args.use_tools)

    writer_log: list[str] = [f"[user]\n{initial_user_prompt}"]
    explicit_submit = False
    end_reason = "step_limit"
    n_calls = 0
    n_errors = 0
    step_idx = 0
    hard_cap = args.max_steps if args.max_steps > 0 else 100000

    while step_idx < hard_cap:
        remaining = args.budget - len(ctx.ids)
        if remaining < args.min_gen:
            end_reason = "budget"
            break
        raw_text, resp_ids, finish = await be.generate(ctx.ids, max_new=remaining)
        ctx.add_model(resp_ids)
        clean = _strip_special(raw_text)
        _think, visible = _split_think(clean) if args.act_thinking else ("", clean)
        writer_log.append(f"[assistant]\n{visible}")

        parsed = PBE.parse_bash_action(visible)
        if parsed.error is not None:
            n_errors += 1
            note = parsed.error
            if finish == "length":
                note += " (response hit the token limit)."
            writer_log.append(f"[user]\n{note}")
            if args.budget - len(ctx.ids) < args.min_gen:
                end_reason = "budget"
                break
            ctx.add_user(note)
            step_idx += 1
            continue

        if parsed.is_submit:
            explicit_submit = True
            end_reason = "submitted"
            break

        n_calls += 1
        assert parsed.command is not None
        res = await asyncio.to_thread(ws.exec_bash, parsed.command, timeout=args.cmd_timeout)
        steps_rem = (args.max_steps - step_idx - 1) if args.max_steps > 0 else None
        obs = PBE.format_observation(
            output=res["output"],
            returncode=res["returncode"],
            exception_info=res["exception_info"],
            max_chars=args.obs_max_chars,
            steps_remaining=steps_rem,
        )
        writer_log.append(f"[user]\n{obs}")
        if args.budget - len(ctx.ids) < args.min_gen:
            end_reason = "budget"
            break
        ctx.add_tool_response(obs)
        step_idx += 1

    return {
        "explicit_submit": explicit_submit,
        "end": end_reason,
        "n_calls": n_calls,
        "n_errors": n_errors,
        "ctx_tokens": len(ctx.ids),
        "writer_transcript": "\n\n".join(writer_log),
        "transcript_text": be.decode(ctx.ids),
    }


async def _run_write_step(
    be: _SGLangClient,
    args: argparse.Namespace,
    previous_memory: str,
    transcript: str,
    eval_summary: str,
) -> tuple[str, int, str]:
    max_prompt_tokens = be.max_model_len - args.write_max_tokens - 1024
    eff_transcript = transcript
    for _ in range(4):
        msgs = PBP.build_write_messages(
            previous_memory=previous_memory,
            transcript=eff_transcript,
            eval_summary=eval_summary,
        )
        prompt_ids = be.encode_chat(
            msgs,
            tools=None,
            thinking=args.write_thinking,
            reasoning_effort=args.reasoning_effort or None,
        )
        if len(prompt_ids) <= max_prompt_tokens:
            break
        # Trim middle of transcript to fit safely within SGLang context.
        keep_chars = max(4000, int(len(eff_transcript) * (max_prompt_tokens / len(prompt_ids)) * 0.85))
        half = keep_chars // 2
        eff_transcript = (
            eff_transcript[:half]
            + f"\n\n... [{len(eff_transcript) - keep_chars} characters elided from middle of transcript] ...\n\n"
            + eff_transcript[-half:]
        )

    raw_text, resp_ids, finish = await be.generate(prompt_ids, max_new=args.write_max_tokens)
    clean = _strip_special(raw_text)
    if args.write_thinking:
        _think, visible = _split_think(clean)
    else:
        visible = clean
    next_memory = visible.strip() or previous_memory
    return next_memory, len(resp_ids), finish


async def run_one_task(
    task_idx: int,
    row: dict[str, Any],
    be: _SGLangClient,
    args: argparse.Namespace,
    eval_sem: asyncio.Semaphore,
    out_dir: Path,
) -> dict[str, Any]:
    meta = dict(row.get("metadata") or {})
    task_dict = meta.get("task") or meta
    task = PBE.TaskSpec.from_dict(task_dict)
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / f"{task.instance_id}.json"
    full_path = res_dir / f"{task.instance_id}.act_full.json.gz"

    if args.resume and res_path.is_file():
        try:
            existing = json.loads(res_path.read_text())
            if existing.get("completed"):
                print(
                    f"[skip] [{task_idx+1}] {task.instance_id} already done "
                    f"final={existing['stream']['final_level']:.3f}",
                    flush=True,
                )
                return existing
        except Exception:
            pass

    work_dir = PBE.build_temp_work_dir(prefix=f"pb_eval_{args.budget}_{task_idx}_")
    best_tar = work_dir / "best_workspace.tar.gz"
    has_best_workspace = False
    best_level = 0.0
    best_passed = 0
    best_total = task.active_tests
    level_prev = 0.0
    memory = ""
    last_summary: str | None = None

    episodes: list[dict[str, Any]] = []
    act_full: list[dict[str, Any]] = []
    levels: list[float] = []
    t_start = time.time()
    error_msg: str | None = None

    try:
        for k in range(args.turns):
            if best_level >= 1.0:
                break

            ws = None
            ep_tar = work_dir / f"turn_{k}_submission.tar.gz"
            try:
                ws = await asyncio.to_thread(
                    PBE.ProgramBenchWorkspace,
                    image=task.image,
                    cpus=args.container_cpus,
                    cmd_timeout=args.cmd_timeout,
                )
                if has_best_workspace and best_tar.exists():
                    await asyncio.to_thread(ws.restore_workspace, best_tar)

                act_prompt = PBP.build_act_user_prompt(
                    memory=memory,
                    turn=k + 1,
                    total_turns=args.turns,
                    best_level=best_level,
                    best_passed=best_passed,
                    best_total=best_total,
                    has_carried_workspace=has_best_workspace,
                    last_summary=last_summary,
                )
                act_res = await _run_act_episode(be, args, ws, act_prompt)
                should_eval = act_res["explicit_submit"] or args.implicit_submit
                if should_eval:
                    await asyncio.to_thread(ws.pack_submission, ep_tar)
            finally:
                if ws is not None:
                    await asyncio.to_thread(ws.cleanup)

            if should_eval and ep_tar.exists():
                async with eval_sem:
                    ev = await asyncio.to_thread(
                        PBE.evaluate_submission,
                        task,
                        ep_tar,
                        docker_cpus=args.eval_cpus,
                        branch_workers=args.eval_branch_workers,
                        branch_retries=args.eval_branch_retries,
                        explicit_submit=act_res["explicit_submit"],
                    )
            else:
                ev = PBE.EvalOutcome(
                    compile_ok=False,
                    passed=0,
                    total=best_total,
                    score=0.0,
                    error_code="no_submission",
                    error_details="episode ended without explicit submission",
                    explicit_submit=False,
                )

            prev_best = best_level
            if ev.compile_ok and ev.score > best_level:
                best_level = ev.score
                best_passed = ev.passed
                best_total = ev.total
                if ep_tar.exists():
                    import shutil

                    shutil.copy2(ep_tar, best_tar)
                    has_best_workspace = True
            elif ev.total > 0 and best_total == 0:
                best_total = ev.total
            ep_tar.unlink(missing_ok=True)

            level = best_level
            gain = max(0.0, level - level_prev)
            levels.append(level)

            eval_summary = PBP.format_last_turn_summary(
                prev_turn=k + 1,
                compile_ok=ev.compile_ok,
                passed=ev.passed,
                total=ev.total,
                raw_score=ev.score,
                prev_best=prev_best,
                new_best=best_level,
                explicit_submit=act_res["explicit_submit"],
                error_code=ev.error_code,
            )

            memory_in = memory
            if best_level < 1.0 and k + 1 < args.turns:
                memory, w_out, w_finish = await _run_write_step(
                    be, args, memory_in, act_res["writer_transcript"], eval_summary
                )
                fmt_ok = PBP.memory_format_ok(memory, memory_in)
            else:
                w_out, w_finish, fmt_ok = 0, "skipped", True

            outcome = {
                "trial_pos": k,
                "level": level,
                "gain": gain,
                "raw_score": ev.score,
                "passed": ev.passed,
                "total": ev.total,
                "compile_ok": ev.compile_ok,
                "explicit_submit": act_res["explicit_submit"],
                "error_code": ev.error_code,
                "error_details": ev.error_details,
                "end": act_res["end"],
                "n_calls": act_res["n_calls"],
                "n_errors": act_res["n_errors"],
                "ctx_tokens": act_res["ctx_tokens"],
                "eval_seconds": ev.wall_seconds,
                "eval_summary": eval_summary,
                "memory_in": memory_in,
                "memory_out": memory,
                "write_tokens": w_out,
                "write_finish": w_finish,
                "write_format_ok": fmt_ok,
            }
            episodes.append(outcome)
            act_full.append({"trial_pos": k, "ctx_tokens": act_res["ctx_tokens"], "text": act_res["transcript_text"]})
            last_summary = eval_summary
            level_prev = level
            print(
                f"[pb_eval budget={args.budget}] [{task_idx+1}] {task.instance_id} ep {k+1}/{args.turns} "
                f"end={act_res['end']} ctx={act_res['ctx_tokens']} calls={act_res['n_calls']} "
                f"compile={int(ev.compile_ok)} pass={ev.passed}/{ev.total} best={best_level:.3f} "
                f"ev_s={ev.wall_seconds:.1f}s write={w_out}/{w_finish} t={time.time()-t_start:.0f}s",
                flush=True,
            )
    except Exception as exc:
        error_msg = f"{exc}\n{traceback.format_exc()}"
        print(f"[pb_eval ERROR] {task.instance_id}: {error_msg}", flush=True)
    finally:
        PBE.cleanup_dir(work_dir)

    n_run = len(levels)
    done_early = best_level >= 1.0 and n_run < args.turns
    level_seq = levels + [1.0] * (args.turns - n_run) if done_early else levels + [best_level] * (args.turns - n_run)

    record = {
        "completed": error_msg is None and (n_run == args.turns or best_level >= 1.0),
        "error": error_msg,
        "instance_id": task.instance_id,
        "budget": args.budget,
        "turns": args.turns,
        "max_steps": args.max_steps,
        "reasoning_effort": args.reasoning_effort or "default(xhigh)",
        "seconds": round(time.time() - t_start, 1),
        "stream": {
            "instance_id": task.instance_id,
            "turns": args.turns,
            "episodes_run": n_run,
            "final_level": best_level,
            "final_passed": best_passed,
            "final_total": best_total,
            "resolved": best_level >= 1.0,
            "levels": level_seq,
        },
        "episodes": episodes,
    }
    tmp_path = res_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record, indent=2))
    os.replace(tmp_path, res_path)
    if act_full:
        with gzip.open(full_path, "wt") as fh:
            json.dump(act_full, fh)
    return record


def summarize(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    done = [r for r in records if r.get("completed")]
    n = len(done)
    turns = args.turns
    per_turn_mean: list[float] = []
    per_turn_resolved: list[float] = []
    for t in range(turns):
        vals = [r["stream"]["levels"][t] for r in done if len(r["stream"]["levels"]) > t]
        per_turn_mean.append(round(sum(vals) / len(vals), 4) if vals else 0.0)
        per_turn_resolved.append(round(sum(1 for v in vals if v >= 1.0) / len(vals), 4) if vals else 0.0)
    auc = round(sum(per_turn_mean) / len(per_turn_mean), 4) if per_turn_mean else 0.0

    all_eps = [ep for r in done for ep in r.get("episodes", [])]
    n_ep = len(all_eps)
    return {
        "budget": args.budget,
        "turns": turns,
        "max_steps": args.max_steps,
        "reasoning_effort": args.reasoning_effort or "default(xhigh)",
        "completed_tasks": n,
        "total_tasks": len(records),
        "mean_final_level": round(sum(r["stream"]["final_level"] for r in done) / n, 4) if n else 0.0,
        "resolved_count": sum(1 for r in done if r["stream"]["final_level"] >= 1.0),
        "resolved_frac": round(sum(1 for r in done if r["stream"]["final_level"] >= 1.0) / n, 4) if n else 0.0,
        "auc_t1_to_tT": auc,
        "per_turn_mean_level": per_turn_mean,
        "per_turn_resolved_frac": per_turn_resolved,
        "episodes_total": n_ep,
        "submit_rate": round(sum(1 for e in all_eps if e["explicit_submit"]) / n_ep, 4) if n_ep else 0.0,
        "compile_ok_rate": round(sum(1 for e in all_eps if e["compile_ok"]) / n_ep, 4) if n_ep else 0.0,
        "budget_trunc_rate": round(sum(1 for e in all_eps if e["end"] == "budget") / n_ep, 4) if n_ep else 0.0,
        "mean_calls_per_ep": round(sum(e["n_calls"] for e in all_eps) / n_ep, 2) if n_ep else 0.0,
        "mean_ctx_tokens_per_ep": round(sum(e["ctx_tokens"] for e in all_eps) / n_ep, 1) if n_ep else 0.0,
        "mean_task_seconds": round(sum(r["seconds"] for r in done) / n, 1) if n else 0.0,
    }


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in Path(args.prompt_data).read_text().splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    urls = [u.strip() for u in args.sglang_urls.split(",") if u.strip()]
    print(
        f"=== Starting ProgramBench Offline Eval: budget={args.budget} turns={args.turns} "
        f"max_steps={args.max_steps} tasks={len(rows)} conc={args.concurrency} "
        f"eval_conc={args.eval_concurrency} servers={len(urls)} out={out_dir} ===",
        flush=True,
    )

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    sampling: dict[str, Any] = {"temperature": args.temperature, "top_p": args.top_p}
    if args.top_k > 0:
        sampling["top_k"] = args.top_k

    limits = httpx.Limits(max_connections=256, max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits) as client:
        clients = [_SGLangClient(tok, client, u, sampling, max_model_len=args.max_model_len) for u in urls]
        task_sem = asyncio.Semaphore(args.concurrency)
        eval_sem = asyncio.Semaphore(args.eval_concurrency)
        completed_records: dict[str, dict[str, Any]] = {}
        summary_lock = asyncio.Lock()

        async def _worker(idx: int, row: dict[str, Any]) -> None:
            async with task_sem:
                be = clients[idx % len(clients)]
                rec = await run_one_task(idx, row, be, args, eval_sem, out_dir)
                async with summary_lock:
                    completed_records[rec["instance_id"]] = rec
                    ordered = [
                        completed_records[r["metadata"]["task"]["instance_id"]]
                        for r in rows
                        if r["metadata"]["task"]["instance_id"] in completed_records
                    ]
                    summ = summarize(ordered, args)
                    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
                    print(
                        f"[SUMMARY budget={args.budget}] {summ['completed_tasks']}/{len(rows)} "
                        f"mean_final={summ['mean_final_level']:.4f} auc={summ['auc_t1_to_tT']:.4f} "
                        f"resolved={summ['resolved_count']}/{summ['completed_tasks']} "
                        f"submit={summ['submit_rate']:.2f} compile={summ['compile_ok_rate']:.2f} "
                        f"trunc={summ['budget_trunc_rate']:.2f} t1..t8={summ['per_turn_mean_level']}",
                        flush=True,
                    )

        await asyncio.gather(*[_worker(i, r) for i, r in enumerate(rows)])

    final_ordered = [
        completed_records[r["metadata"]["task"]["instance_id"]]
        for r in rows
        if r["metadata"]["task"]["instance_id"] in completed_records
    ]
    final_summ = summarize(final_ordered, args)
    (out_dir / "summary.json").write_text(json.dumps(final_summ, indent=2))
    print("=== FINAL SUMMARY ===", flush=True)
    print(json.dumps(final_summ, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt-data", default=str(REPO_ROOT / "examples/programbench/data/heldout_streams.jsonl"))
    p.add_argument("--model-path", default="/scratch/qixinx/models/Qwen3.8-27B")
    p.add_argument("--sglang-urls", default="http://127.0.0.1:30000,http://127.0.0.1:30001,http://127.0.0.1:30002,http://127.0.0.1:30003")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--budget", type=int, default=32768)
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=0, help="0 = unlimited (budget/submit only)")
    p.add_argument("--min-gen", type=int, default=256)
    p.add_argument("--write-max-tokens", type=int, default=8192)
    p.add_argument("--max-model-len", type=int, default=147456)
    p.add_argument("--cmd-timeout", type=int, default=180)
    p.add_argument("--obs-max-chars", type=int, default=10000)
    p.add_argument("--container-cpus", type=int, default=4)
    p.add_argument("--eval-cpus", type=int, default=4)
    p.add_argument("--eval-branch-workers", type=int, default=2)
    p.add_argument("--eval-branch-retries", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--eval-concurrency", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--reasoning-effort", default="", help="Empty = template default (xhigh)")
    p.add_argument("--use-tools", action="store_true", default=True)
    p.add_argument("--act-thinking", action="store_true", default=True)
    p.add_argument("--write-thinking", action="store_true", default=True)
    p.add_argument("--implicit-submit", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
