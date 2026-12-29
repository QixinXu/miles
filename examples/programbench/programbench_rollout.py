"""Miles rollout for recursive RIME on ProgramBench / ProgramLab (Protocol B).

Mirrors examples/gridpath/gridpath_rollout.py:
  - One prompt row = one ProgramLab or ProgramBench task attempted for T episodes (PB_TURNS).
  - Protocol B carry: each episode starts in a fresh offline cleanroom container with the
    highest-scoring previous workspace restored (preserving the reference `./executable`) plus
    the carry-forward text memory and a scalar summary of the previous attempt's evaluation.
  - ACT runs multi-turn bash interaction in thinking mode using an append-only token buffer
    (_ActTokenCtx) so rollout and training token sequences match byte for byte.
  - At episode end, `/workspace` is packed into `submission.tar.gz` and scored by ProgramBench's
    official evaluator to obtain `raw_score = passed / total in [0, 1]`.
  - Rewards:
      level_k = max_{j <= k} score_j in [0, 1]  (best hidden-test pass rate so far)
      gain_k  = level_k - level_{k-1} >= 0      (ACT default reward; PB_TASK_REWARD=level optional)
      WRITE   = gated_windowed over level_seq   (always level; skipped post-100% episodes fill 1.0)
  - Advantage post-processing lives in examples/programbench/programbench_advantage.py
    (default PB_ACT_ADV_MODE=abs_gain).
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.openai_endpoint_utils import truncate_samples_by_total_tokens
from miles.utils.http_utils import post
from miles.utils.types import Sample

from examples.programbench import pb_env as PBE
from examples.programbench import prompts as PBP

_DIMS = ("new_discoveries", "error_correction", "verification_targets", "non_redundant_change")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def episode_config(meta: dict[str, Any]) -> SimpleNamespace:
    """Episode and WRITE limits shared by train and eval."""
    return SimpleNamespace(
        turns=int(_env("PB_TURNS", "") or meta.get("turns") or 8),
        budget=int(_env("PB_BUDGET", "32768")),
        min_gen=int(_env("PB_MIN_GEN", "256")),
        max_steps=int(_env("PB_MAX_STEPS", "0")),
        cmd_timeout=int(_env("PB_CMD_TIMEOUT", "180")),
        container_cpus=int(_env("PB_CONTAINER_CPUS", "8")),
        eval_cpus=int(_env("PB_EVAL_CPUS", "8")),
        eval_branch_workers=int(_env("PB_EVAL_BRANCH_WORKERS", "1")),
        eval_branch_retries=int(_env("PB_EVAL_BRANCH_RETRIES", "1")),
        container_memory=_env("PB_CONTAINER_MEMORY", ""),
        container_user=_env("PB_CONTAINER_USER", ""),
        use_tools=_env_flag("PB_USE_TOOLS", True),
        act_thinking=_env_flag("PB_ACT_THINKING", True),
        write_thinking=_env_flag("PB_WRITE_THINKING", True),
        reasoning_effort=_env("PB_REASONING_EFFORT", ""),
        write_max_tokens=int(_env("PB_WRITE_MAX_TOKENS", "25600")),
        task_reward=_env("PB_TASK_REWARD", "gain"),  # "gain" (default) or "level"
        implicit_submit=_env_flag("PB_IMPLICIT_SUBMIT", False),
        write_window=int(_env("PB_WRITE_WINDOW", "3")),
        write_bonus=float(_env("PB_WRITE_FORMAT_BONUS", "0.1")),
        train_act_only=_env_flag("PB_TRAIN_ACT_ONLY", False) or _env_flag("CODEBASE_TRAIN_ACT_ONLY", False),
        obs_max_chars=int(_env("PB_OBS_MAX_CHARS", "10000")),
        allow_unconfigured_prompts=_env_flag("PB_ALLOW_UNCONFIGURED_PROMPTS", False),
    )


# --------------------------------------------------------------------------- token helpers


def _split_think(text: str) -> tuple[str, str]:
    """Split Qwen3.5 thinking output into (think, visible).

    The open `<think>` tag is in the generation prompt, so outputs contain `</think>`.
    An unclosed think block yields empty visible text.
    """
    raw = text or ""
    if "</think>" in raw:
        think, visible = raw.split("</think>", 1)
        return think.strip(), visible.strip()
    if "<think>" in raw:
        return raw.split("<think>", 1)[1].strip(), ""
    return "", raw.strip()


def _strip_special(text: str) -> str:
    return (text or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


class _MilesBackend:
    """SGLang router client recording every generation call for exact TITO sample packing."""

    def __init__(self, tokenizer, url: str, sampling: dict[str, Any]):
        self.tok = tokenizer
        self.url = url
        self.sampling = sampling
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.calls: list[dict[str, Any]] = []
        self.last_ids: list[int] = []

    def reset(self) -> None:
        self.calls, self.last_ids = [], []

    def encode_chat(
        self,
        messages: list[dict[str, str]],
        tools: list | None,
        thinking: bool,
        reasoning_effort: str = "",
    ) -> list[int]:
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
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

    async def generate(self, ids: list[int], max_new: int) -> tuple[str, list[int], list[float], str]:
        payload = {
            "input_ids": list(ids),
            "sampling_params": {**self.sampling, "max_new_tokens": int(max_new)},
            "return_logprob": True,
        }
        out = await post(self.url, payload)
        meta = out["meta_info"]
        pairs = meta.get("output_token_logprobs") or []
        resp_ids = [int(x[1]) for x in pairs]
        lps = [float(x[0]) if x[0] is not None else 0.0 for x in pairs]
        finish = (meta.get("finish_reason") or {}).get("type", "stop")
        text = out.get("text", "")
        if not resp_ids and text:
            resp_ids = self.encode(text)
            lps = [0.0] * len(resp_ids)
        self.calls.append({"start": len(ids), "resp": resp_ids, "lps": lps, "finish": finish})
        self.last_ids = list(ids)
        return text, resp_ids, lps, finish


class _ActTokenCtx:
    """Append-only token buffer matching Qwen3.5/3.8 ChatML rendering for TITO ACT training."""

    def __init__(self, be: _MilesBackend, prompt_ids: list[int], *, thinking: bool = True, use_tools: bool = False):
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


def _closed(be: _MilesBackend, call: dict[str, Any]) -> tuple[list[int], list[float]]:
    ids, lps = list(call["resp"]), list(call["lps"])
    if not ids or ids[-1] != be.im_end:
        ids.append(be.im_end)
        lps.append(0.0)
    return ids, lps


def _pack_act_sample(be: _MilesBackend, seed: Sample, trial_pos: int, attach_lps: bool) -> Sample | None:
    if not be.calls:
        return None
    prompt_len = be.calls[0]["start"]
    last_resp, last_lps = _closed(be, be.calls[-1])
    tokens = be.last_ids + last_resp
    n = len(tokens) - prompt_len
    if n <= 0:
        return None
    mask, lps = [0] * n, [0.0] * n
    for c in be.calls:
        r, lp = _closed(be, c) if c is not be.calls[-1] else (last_resp, last_lps)
        if tokens[c["start"] : c["start"] + len(r)] != r:
            print(
                f"[programbench_rollout] WARNING ACT token mismatch at call start {c['start']}; sample dropped",
                flush=True,
            )
            return None
        for j in range(len(r)):
            mask[c["start"] - prompt_len + j] = 1
            lps[c["start"] - prompt_len + j] = lp[j]
    return Sample(
        group_index=seed.group_index,
        index=seed.index,
        prompt="(packed programbench episode, token ctx)",
        tokens=tokens,
        response="(packed programbench episode)",
        response_length=n,
        loss_mask=mask,
        rollout_log_probs=lps if attach_lps else None,
        status=Sample.Status.COMPLETED,
        metadata={"phase": "act", "trial_pos": int(trial_pos)},
    )


def _pack_write_sample(be: _MilesBackend, seed: Sample, rewrite_idx: int) -> Sample | None:
    if not be.calls or not be.calls[-1]["resp"]:
        return None
    c = be.calls[-1]
    status = {"length": Sample.Status.TRUNCATED, "abort": Sample.Status.ABORTED}.get(
        c["finish"], Sample.Status.COMPLETED
    )
    return Sample(
        group_index=seed.group_index,
        index=seed.index,
        prompt="(programbench memory update)",
        tokens=be.last_ids + list(c["resp"]),
        response="(programbench memory update)",
        response_length=len(c["resp"]),
        loss_mask=[1] * len(c["resp"]),
        rollout_log_probs=list(c["lps"]),
        status=status,
        metadata={"phase": "write", "rewrite_idx": int(rewrite_idx)},
    )


# --------------------------------------------------------------------------- ACT & WRITE loops


async def _run_act_episode(
    be: _MilesBackend,
    cfg: SimpleNamespace,
    ws: PBE.ProgramBenchWorkspace,
    initial_user_prompt: str,
) -> dict[str, Any]:
    """Run one multi-step ACT episode inside ``ws`` until submit, step cap, or token budget."""
    messages = [
        {"role": "system", "content": PBP.ACT_SYSTEM_TEMPLATE},
        {"role": "user", "content": initial_user_prompt},
    ]
    tools = PBE.BASH_TOOL_SCHEMA if cfg.use_tools else None
    effort = getattr(cfg, "reasoning_effort", "")
    prompt_ids = (
        be.encode_chat(messages, tools=tools, thinking=cfg.act_thinking, reasoning_effort=effort)
        if effort
        else be.encode_chat(messages, tools=tools, thinking=cfg.act_thinking)
    )
    ctx = _ActTokenCtx(be, prompt_ids, thinking=cfg.act_thinking, use_tools=cfg.use_tools)

    writer_log: list[str] = [f"[user]\n{initial_user_prompt}"]
    explicit_submit = False
    end_reason = "step_limit"
    n_calls = 0
    hard_cap = cfg.max_steps if cfg.max_steps > 0 else 100000

    for step_idx in range(hard_cap):
        remaining = cfg.budget - len(ctx.ids)
        if remaining < cfg.min_gen:
            end_reason = "budget"
            break
        raw_text, resp_ids, _lps, finish = await be.generate(ctx.ids, max_new=remaining)
        ctx.add_model(resp_ids)
        clean = _strip_special(raw_text)
        _think, visible = _split_think(clean) if cfg.act_thinking else ("", clean)
        writer_log.append(f"[assistant]\n{visible}")

        parsed = PBE.parse_bash_action(visible)
        if parsed.error is not None:
            note = parsed.error
            if finish == "length":
                note += " (response hit the token limit)."
            writer_log.append(f"[user]\n{note}")
            if cfg.budget - len(ctx.ids) < cfg.min_gen:
                end_reason = "budget"
                break
            ctx.add_user(note)
            continue

        if parsed.is_submit:
            explicit_submit = True
            end_reason = "submitted"
            break

        n_calls += 1
        assert parsed.command is not None
        res = await asyncio.to_thread(ws.exec_bash, parsed.command, timeout=cfg.cmd_timeout)
        steps_rem = (cfg.max_steps - step_idx - 1) if cfg.max_steps > 0 else None
        obs = PBE.format_observation(
            output=res["output"],
            returncode=res["returncode"],
            exception_info=res["exception_info"],
            max_chars=cfg.obs_max_chars,
            steps_remaining=steps_rem,
        )
        writer_log.append(f"[user]\n{obs}")
        if cfg.budget - len(ctx.ids) < cfg.min_gen:
            end_reason = "budget"
            break
        ctx.add_tool_response(obs)

    return {
        "explicit_submit": explicit_submit,
        "end": end_reason,
        "n_calls": n_calls,
        "ctx_tokens": len(ctx.ids),
        "writer_transcript": "\n\n".join(writer_log),
        "transcript_text": be.decode(ctx.ids),
    }


async def _run_write_step(
    be: _MilesBackend,
    cfg: SimpleNamespace,
    previous_memory: str,
    transcript: str,
    eval_summary: str,
) -> tuple[str, int, str]:
    """Run one WRITE step to produce the updated carry-forward memory."""
    msgs = PBP.build_write_messages(
        previous_memory=previous_memory,
        transcript=transcript,
        eval_summary=eval_summary,
        allow_unconfigured=cfg.allow_unconfigured_prompts,
    )
    effort = getattr(cfg, "reasoning_effort", "")
    prompt_ids = (
        be.encode_chat(msgs, tools=None, thinking=cfg.write_thinking, reasoning_effort=effort)
        if effort
        else be.encode_chat(msgs, tools=None, thinking=cfg.write_thinking)
    )
    raw_text, resp_ids, _lps, finish = await be.generate(prompt_ids, max_new=cfg.write_max_tokens)
    clean = _strip_special(raw_text)
    if cfg.write_thinking:
        _think, visible = _split_think(clean)
    else:
        visible = clean
    next_memory = visible.strip() or previous_memory
    return next_memory, len(resp_ids), finish


# --------------------------------------------------------------------------- trajectories


def _write_trajectory(record: dict[str, Any]) -> None:
    root = os.environ.get("PB_TRAJ_DIR", "").strip()
    if not root:
        return
    act_full = record.pop("act_full", None)
    try:
        rid = record.get("rollout_id")
        sub = f"eval_{rid}" if record.get("evaluation") else f"rollout_{rid}"
        d = Path(root) / sub
        d.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{record['episode_id']}_{record['index']}")
        with open(d / (stem + ".json"), "w") as fh:
            json.dump(record, fh)
        if act_full:
            with gzip.open(d / (stem + ".act_full.json.gz"), "wt") as fh:
                json.dump(act_full, fh)
    except Exception as exc:
        print(f"[programbench_rollout] trajectory write failed: {exc}", flush=True)


# --------------------------------------------------------------------------- main rollout entrypoint


async def run_stream(
    *,
    args,
    state,
    seed: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool,
    backend_factory: Callable[..., Any] | None = None,
    workspace_factory: Callable[..., Any] | None = None,
    evaluator_fn: Callable[..., PBE.EvalOutcome] | None = None,
    judge_fn: Callable[[str, str], Any] | None = None,
) -> GenerateFnOutput:
    """Core stream runner with injectable dependencies for deterministic unit testing."""
    meta = dict(seed.metadata or {})
    task_dict = meta.get("task") or meta
    task = PBE.TaskSpec.from_dict(task_dict)
    cfg = episode_config(meta)

    sp = sampling_params or {}
    sampling = {"temperature": sp.get("temperature", 1.0), "top_p": sp.get("top_p", 1.0)}
    if (sp.get("top_k") or -1) > 0:
        sampling["top_k"] = sp["top_k"]

    if backend_factory is not None:
        be = backend_factory(state.tokenizer, sampling)
    else:
        url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
        be = _MilesBackend(state.tokenizer, url, sampling)

    attach_lps = bool(getattr(args, "use_tis", False) or getattr(args, "get_mismatch_metrics", False))
    split = meta.get("split") or ("heldout" if evaluation else "train")
    episode_id = f"{split}:{task.instance_id}:{seed.group_index}"
    rollout_id = meta.get("_eval_rollout_id", getattr(args, "alchemy_current_rollout_id", None))

    work_dir = PBE.build_temp_work_dir(prefix=f"pb_stream_{seed.group_index}_{seed.index}_")
    best_tar = work_dir / "best_workspace.tar.gz"
    has_best_workspace = False
    best_level = 0.0
    best_passed = 0
    best_total = task.active_tests
    level_prev = 0.0
    memory = ""
    last_summary: str | None = None

    samples: list[Sample] = []
    write_points: list[dict[str, Any]] = []
    summaries: list[str] = []
    episodes: list[dict[str, Any]] = []
    act_full: list[dict[str, Any]] = []
    task_rewards: list[float] = []
    levels: list[float] = []
    t_start = time.time()

    try:
        for k in range(cfg.turns):
            if best_level >= 1.0:
                break

            ws = None
            try:
                if workspace_factory is not None:
                    ws = workspace_factory(task, cfg)
                else:
                    ws = await asyncio.to_thread(
                        PBE.ProgramBenchWorkspace,
                        image=task.image,
                        cpus=cfg.container_cpus,
                        cmd_timeout=cfg.cmd_timeout,
                        memory_limit=cfg.container_memory,
                        user=cfg.container_user,
                    )
                if has_best_workspace and best_tar.exists():
                    await asyncio.to_thread(ws.restore_workspace, best_tar)

                act_prompt = PBP.build_act_user_prompt(
                    memory=memory,
                    turn=k + 1,
                    total_turns=cfg.turns,
                    best_level=best_level,
                    best_passed=best_passed,
                    best_total=best_total,
                    has_carried_workspace=has_best_workspace,
                    last_summary=last_summary,
                )
                be.reset()
                act_res = await _run_act_episode(be, cfg, ws, act_prompt)
                act_sample = _pack_act_sample(be, seed, k, attach_lps)

                should_eval = act_res["explicit_submit"] or cfg.implicit_submit
                ep_tar = work_dir / f"turn_{k}_submission.tar.gz"
                if should_eval:
                    await asyncio.to_thread(ws.pack_submission, ep_tar)
                    if evaluator_fn is not None:
                        ev = await asyncio.to_thread(evaluator_fn, task, ep_tar, act_res["explicit_submit"])
                    else:
                        ev = await asyncio.to_thread(
                            PBE.evaluate_submission,
                            task,
                            ep_tar,
                            docker_cpus=cfg.eval_cpus,
                            branch_workers=cfg.eval_branch_workers,
                            branch_retries=cfg.eval_branch_retries,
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
            finally:
                if ws is not None:
                    await asyncio.to_thread(ws.cleanup)

            prev_best = best_level
            if ev.compile_ok and ev.score > best_level:
                best_level = ev.score
                best_passed = ev.passed
                best_total = ev.total
                if ep_tar.exists():
                    shutil.copy2(ep_tar, best_tar)
                    has_best_workspace = True
            elif ev.total > 0 and best_total == 0:
                best_total = ev.total
            ep_tar.unlink(missing_ok=True)

            level = best_level
            gain = max(0.0, level - level_prev)
            reward = level if cfg.task_reward == "level" else gain
            task_rewards.append(reward)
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

            outcome = {
                "trial_pos": k,
                "reward": reward,
                "level": level,
                "gain": gain,
                "raw_score": ev.score,
                "passed": ev.passed,
                "total": ev.total,
                "compile_ok": ev.compile_ok,
                "valid_submit": ev.valid_submit,
                "explicit_submit": act_res["explicit_submit"],
                "success": bool(ev.compile_ok and ev.score > prev_best),
                "error_code": ev.error_code,
                "end": act_res["end"],
                "n_calls": act_res["n_calls"],
                "ctx_tokens": act_res["ctx_tokens"],
                "eval_seconds": ev.wall_seconds,
            }

            if act_sample is not None and not evaluation:
                act_sample.metadata["overlong_pre_truncate"] = len(act_sample.tokens) > int(args.seq_length)
                kept = truncate_samples_by_total_tokens([act_sample], int(args.seq_length), state.tokenizer)
                act_sample = kept[0] if kept else None
            if act_sample is not None:
                act_sample.reward = reward
                act_sample.metadata = {
                    **{k2: v for k2, v in meta.items() if k2 != "task"},
                    **act_sample.metadata,
                    "episode_id": episode_id,
                    "instance_id": task.instance_id,
                    "difficulty": task.difficulty,
                    "language": task.language,
                    **outcome,
                }
                samples.append(act_sample)

            # WRITE step runs after every executed episode so every ACT episode has a memory delta.
            memory_in = memory
            be.reset()
            memory, w_out, w_finish = await _run_write_step(
                be, cfg, memory_in, act_res["writer_transcript"], eval_summary
            )
            summaries.append(memory)
            write_sample = _pack_write_sample(be, seed, k)
            if write_sample is not None and not evaluation:
                write_sample.metadata["overlong_pre_truncate"] = len(write_sample.tokens) > int(args.seq_length)
                kept_w = truncate_samples_by_total_tokens([write_sample], int(args.seq_length), state.tokenizer)
                if kept_w:
                    write_points.append({"k": k, "sample": kept_w[0], "memory": memory, "previous": memory_in})

            act_full.append({"trial_pos": k, "ctx_tokens": act_res["ctx_tokens"], "text": act_res["transcript_text"]})
            episodes.append(
                {
                    **outcome,
                    "eval_summary": eval_summary,
                    "memory_in": memory_in,
                    "memory_out": memory,
                    "write_finish": w_finish,
                    "write_tokens": w_out,
                    "writer_transcript": act_res["writer_transcript"],
                }
            )
            last_summary = eval_summary
            level_prev = level
            print(
                f"[pb_progress] {episode_id}#{seed.index} ep {k + 1}/{cfg.turns} end={act_res['end']} "
                f"ctx={act_res['ctx_tokens']} calls={act_res['n_calls']} compile={int(ev.compile_ok)} "
                f"pass={ev.passed}/{ev.total} best={best_level:.3f} reward={reward:.3f} "
                f"write={w_out}/{w_finish} t={time.time() - t_start:.0f}s",
                flush=True,
            )
    except NotImplementedError:
        raise
    except Exception as exc:
        import traceback

        print(f"[programbench_rollout] STREAM ABORTED {episode_id}: {exc}\n{traceback.format_exc()}", flush=True)
    finally:
        PBE.cleanup_dir(work_dir)

    n_run = len(task_rewards)
    done_early = best_level >= 1.0 and n_run < cfg.turns
    skipped_act = 1.0 if cfg.task_reward == "level" else 0.0
    full_rewards = task_rewards + [skipped_act] * (cfg.turns - n_run) if done_early else list(task_rewards)
    level_seq = levels + [1.0] * (cfg.turns - n_run) if done_early else list(levels)

    virtual: dict[str, float] = {}
    if done_early and not evaluation:
        virtual = {str(k): skipped_act for k in range(n_run, cfg.turns)}
        for s in samples:
            s.metadata = {
                **(s.metadata or {}),
                "virtual_act": virtual,
                "stream_uid": f"{seed.group_index}:{seed.index}",
            }

    if not evaluation and write_points and not cfg.train_act_only:
        from examples.codebase_adaption.codebase_advantage import gated_windowed_rewards

        fmt = {wp["k"]: PBP.memory_format_ok(wp["memory"], wp["previous"]) for wp in write_points}
        w_rewards = gated_windowed_rewards(level_seq, fmt, window=cfg.write_window, bonus=cfg.write_bonus)
        for wp in write_points:
            k = wp["k"]
            if k not in w_rewards or k + 1 >= n_run:
                continue
            s = wp["sample"]
            s.reward = float(w_rewards[k])
            s.metadata = {
                **{k2: v for k2, v in meta.items() if k2 != "task"},
                **s.metadata,
                **({"virtual_act": virtual, "stream_uid": f"{seed.group_index}:{seed.index}"} if done_early else {}),
                "episode_id": episode_id,
                "instance_id": task.instance_id,
                "difficulty": task.difficulty,
                "language": task.language,
                "downstream_trial_pos": k + 1,
                "write_signal": "format_gated_windowed",
                "format_ok": bool(fmt[k]),
            }
            samples.append(s)

    explore: dict[int, dict[str, Any]] = {}
    if not evaluation and summaries:
        from examples.codebase_adaption.codebase_advantage import explore_beta

        if explore_beta(args) > 0:
            if judge_fn is None:
                from examples.programbench.programbench_judge import judge_explore as _judge_fn
            else:
                _judge_fn = judge_fn
            prevs = [""] + summaries[:-1]
            results = await asyncio.gather(*[_judge_fn(prevs[k], summaries[k]) for k in range(len(summaries))])
            explore = {k: r for k, r in enumerate(results) if r is not None}
            if len(explore) < len(summaries):
                print(
                    f"[programbench_judge] WARNING stream {episode_id}: "
                    f"judge coverage {len(explore)}/{len(summaries)}",
                    flush=True,
                )
            for s in samples:
                md = s.metadata or {}
                r = explore.get(md.get("trial_pos")) if md.get("phase") == "act" else None
                if r is not None:
                    md["explore_score"] = r["explore_score"]
                    md["explore_dims"] = {d: r[d] for d in _DIMS}

    stream = {
        "instance_id": task.instance_id,
        "dataset": task.dataset,
        "difficulty": task.difficulty,
        "language": task.language,
        "turns": cfg.turns,
        "train_act_only": bool(cfg.train_act_only),
        "episodes_run": n_run,
        "final_level": best_level,
        "final_passed": best_passed,
        "final_total": best_total,
        "task_rewards": full_rewards,
        "levels": level_seq,
    }
    for s in samples:
        s.metadata = {**(s.metadata or {}), "programbench_stream": stream}

    _write_trajectory(
        {
            "episode_id": episode_id,
            "group_index": seed.group_index,
            "index": seed.index,
            "rollout_id": rollout_id,
            "evaluation": bool(evaluation),
            "config": vars(cfg),
            "stream": stream,
            "episodes": episodes,
            "write_rewards": {
                str(s.metadata["downstream_trial_pos"] - 1): s.reward
                for s in samples
                if (s.metadata or {}).get("phase") == "write"
            },
            "act_explore": explore,
            "seconds": round(time.time() - t_start, 1),
            "act_full": act_full,
        }
    )
    return GenerateFnOutput(samples=samples)


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    """Miles custom generate entrypoint."""
    return await run_stream(
        args=input.args,
        state=input.state,
        seed=input.sample,
        sampling_params=input.sampling_params,
        evaluation=bool(input.evaluation),
    )
