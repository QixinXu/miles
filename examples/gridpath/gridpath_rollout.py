"""Miles rollout for RIME on gridpath (grid longest path, one grid attempted over T episodes).

Same algorithm as examples/codebase_adaption (RIME): one policy plays ACT and WRITE; ACT samples are
rewarded by the task reward of their episode, WRITE samples by the improvement reward
(gated_windowed: format_ok * (mean(r[k+1..k+K]) - mean(r[k-K+1..k])) + bonus * format_ok), and the ACT
advantage gets the exploration shaping (beta * standardized judge score of the memory delta
M_{k-1} -> M_k). Advantages, grouping and zero-std filtering are the codebase_adaption code itself
(codebase_advantage.reward_post_process, codebase_rollout_filter); only the environment side lives here.

One prompt row = one stream: a grid record (gen_grids.py format) attempted for T episodes. Each episode
is the offline-evaluation episode (offline_eval.run_turn: carry prompt from the stream's longest valid
path so far with the memory prepended, tool calls on grid_env, append-only token context, thinking on),
followed by the WRITE step (offline_eval.write_memory, prompts.py version GRIDPATH_WRITE_PROMPT). The
episode limits for training are set by env (GRIDPATH_BUDGET context tokens, GRIDPATH_MAX_CALLS,
GRIDPATH_MAX_SUBMITS); the generation calls go through a backend adapter that records every request,
so the ACT/WRITE training sequences are exactly the token sequences the engine saw.

Rewards (user 2026-11-25). level_k = (L_k - len0) / (oracle_len - len0), L_k = longest valid path held after
episode k (explicit submissions only: GRIDPATH_IMPLICIT_SUBMIT=0 by default, so an episode that never submits
scores nothing).
  ACT sample of episode k (GRIDPATH_TASK_REWARD): gain (default) r_k = level_k - level_{k-1}, i.e. what this
      episode added, 0 if it did not make the path longer; level r_k = level_k.
  WRITE: gated_windowed over the level sequence (always level).
A stream that reaches the optimum stops. Its skipped episodes are level 1 in the WRITE windows, and enter the
ACT group statistics of their positions with the reward they would have earned (gain 0 / level 1) without
producing samples (metadata virtual_act, used by gridpath_advantage.reward_post_process). Only memories
followed by at least one executed episode get a WRITE sample.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import re
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.openai_endpoint_utils import truncate_samples_by_total_tokens
from miles.utils.http_utils import post
from miles.utils.types import Sample

from examples.gridpath import offline_eval as OE

_DIMS = ("new_discoveries", "error_correction", "verification_targets", "non_redundant_change")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()  # ray forwards unset vars as "" -> default
    return value or default


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def episode_config(meta: dict) -> SimpleNamespace:
    """Episode/WRITE limits shared by train and eval (offline_eval.run_turn / write_memory read these)."""
    return SimpleNamespace(
        turns=int(_env("GRIDPATH_TURNS", "") or meta.get("turns") or 8),  # the run's GRIDPATH_TURNS wins over the prompt file
        budget=int(_env("GRIDPATH_BUDGET", "20480")),
        min_gen=int(_env("GRIDPATH_MIN_GEN", "256")),
        max_calls=int(_env("GRIDPATH_MAX_CALLS", "100")),
        max_submits=int(_env("GRIDPATH_MAX_SUBMITS", "2")),
        max_nudges=int(_env("GRIDPATH_MAX_NUDGES", "5")),
        write_prompt=_env("GRIDPATH_WRITE_PROMPT", "v4"),
        write_max_tokens=int(_env("GRIDPATH_WRITE_MAX_TOKENS", "16384")),
        write_thinking=_env_flag("GRIDPATH_WRITE_THINKING", True),
        write_transcript_chars=0,
        task_reward=_env("GRIDPATH_TASK_REWARD", "gain"),  # ACT reward; WRITE windows always use the level
        implicit_submit=_env_flag("GRIDPATH_IMPLICIT_SUBMIT", False),
        write_window=int(_env("GRIDPATH_WRITE_WINDOW", "3")),
        write_bonus=float(_env("GRIDPATH_WRITE_FORMAT_BONUS", "0.1")),
    )


# --------------------------------------------------------------------------- backend adapter


class _MilesBackend:
    """offline_eval backend interface on miles' sglang router. Every generate call is recorded
    (context length at the call, response ids, sampler log-probs, finish) so the training sample can
    be rebuilt from the append-only context: model tokens get loss mask 1, injected tokens 0."""

    def __init__(self, tokenizer, url: str, sampling: dict):
        self.tok = tokenizer
        self.url = url
        self.sampling = sampling
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.calls: list[dict] = []
        self.last_ids: list[int] = []

    def reset(self) -> None:
        self.calls, self.last_ids = [], []

    def encode_chat(self, messages: list[dict], tools: list | None, thinking: bool) -> list[int]:
        kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": thinking}
        if tools:
            kw["tools"] = tools
        return self.encode(self.tok.apply_chat_template(messages, **kw))

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self.tok(text, add_special_tokens=False)["input_ids"]]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    async def generate(self, ids: list[int], max_new: int, key: int) -> tuple[str, list[int], str]:
        payload = {"input_ids": list(ids), "sampling_params": {**self.sampling, "max_new_tokens": int(max_new)}, "return_logprob": True}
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
        return text, resp_ids, finish


def _closed(be: _MilesBackend, call: dict) -> tuple[list[int], list[float]]:
    """Response ids as appended by offline_eval.TokenCtx.add_model (a missing <|im_end|> is added;
    the forced token is trained like the codebase thinking path, with sampler log-prob 0)."""
    ids, lps = list(call["resp"]), list(call["lps"])
    if not ids or ids[-1] != be.im_end:
        ids.append(be.im_end)
        lps.append(0.0)
    return ids, lps


def _pack_act_sample(be: _MilesBackend, seed: Sample, trial_pos: int, attach_lps: bool) -> Sample | None:
    """ACT sample = the episode's context up to the end of its last model output."""
    if not be.calls:
        return None
    prompt_len = be.calls[0]["start"]
    last_resp, last_lps = _closed(be, be.calls[-1])
    tokens = be.last_ids + last_resp
    n = len(tokens) - prompt_len
    mask, lps = [0] * n, [0.0] * n
    for c in be.calls:
        r, lp = _closed(be, c) if c is not be.calls[-1] else (last_resp, last_lps)
        if tokens[c["start"] : c["start"] + len(r)] != r:  # the append-only invariant broke: do not train on it
            print(f"[gridpath_rollout] WARNING ACT token mismatch at call start {c['start']}; sample dropped", flush=True)
            return None
        for j in range(len(r)):
            mask[c["start"] - prompt_len + j] = 1
            lps[c["start"] - prompt_len + j] = lp[j]
    return Sample(
        group_index=seed.group_index,
        index=seed.index,
        prompt="(packed gridpath episode, token ctx)",
        tokens=tokens,
        response="(packed gridpath episode)",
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
    status = {"length": Sample.Status.TRUNCATED, "abort": Sample.Status.ABORTED}.get(c["finish"], Sample.Status.COMPLETED)
    return Sample(
        group_index=seed.group_index,
        index=seed.index,
        prompt="(gridpath memory update)",
        tokens=be.last_ids + list(c["resp"]),
        response="(gridpath memory update)",
        response_length=len(c["resp"]),
        loss_mask=[1] * len(c["resp"]),
        rollout_log_probs=list(c["lps"]),
        status=status,
        metadata={"phase": "write", "rewrite_idx": int(rewrite_idx)},
    )


# --------------------------------------------------------------------------- WRITE format gate

_SECTIONS = (
    re.compile(r"^###\s*Grid Facts\s*$", re.M),
    re.compile(r"^###\s*Attempts\s*&\s*Lessons\s*$", re.M),
    re.compile(r"^###\s*General Moves\s*$", re.M),
)
_ANY_HEADER = re.compile(r"^###\s+.*$", re.M)
_BULLET = re.compile(r"^\s*[-*]\s+\S")
_PROMPT_MARKERS = ("[Memory of what you've learned so far]", "Above is the entire transcript", "Update the running memory in EXACTLY", "<tool_call>")


def memory_format_ok(memory: str, prev_memory: str | None = None, *, min_bullets: int = 2) -> bool:
    """The codebase_adaption strict gate (codebase_advantage.memory_format_ok) for the v4 sections:
    exactly one header per section and no other ### header, no prompt echo, >= min_bullets bullets per
    section, not a verbatim copy of the previous memory. v2-v4 have three sections, v1 two."""
    m = memory or ""
    sections = _SECTIONS if _env("GRIDPATH_WRITE_PROMPT", "v4") != "v1" else _SECTIONS[:2]
    if any(len(h.findall(m)) != 1 for h in sections) or len(_ANY_HEADER.findall(m)) != len(sections):
        return False
    if any(mark in m for mark in _PROMPT_MARKERS):
        return False
    if prev_memory is not None and m.strip() == (prev_memory or "").strip():
        return False
    heads = list(_ANY_HEADER.finditer(m))
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(m)
        if sum(1 for ln in m[h.end() : end].splitlines() if _BULLET.match(ln)) < min_bullets:
            return False
    return True


# --------------------------------------------------------------------------- trajectories


def _write_trajectory(record: dict) -> None:
    root = os.environ.get("GRIDPATH_TRAJ_DIR", "").strip()
    if not root:
        return
    act_full = record.pop("act_full", None)
    try:
        # one directory per eval (eval_<rollout_id>): a single "eval" directory made every eval overwrite the previous
        # one, since the held-out streams have the same episode_id/index each time (2026-12-03)
        rid = record.get("rollout_id")
        sub = f"eval_{rid}" if record.get("evaluation") else f"rollout_{rid}"
        d = Path(root) / sub
        d.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{record['episode_id']}_{record['index']}")
        with open(d / (stem + ".json"), "w") as fh:
            json.dump(record, fh)
        # full ACT context of each episode, thinking included (writer_transcript in the record has no thinking)
        if act_full:
            with gzip.open(d / (stem + ".act_full.json.gz"), "wt") as fh:
                json.dump(act_full, fh)
    except Exception as exc:  # auditing must never break a rollout
        print(f"[gridpath_rollout] trajectory write failed: {exc}", flush=True)


# --------------------------------------------------------------------------- generate


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args, state, seed = input.args, input.state, input.sample
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    meta = dict(seed.metadata or {})
    rec = meta["grid"]
    cfg = episode_config(meta)
    sp = input.sampling_params or {}
    sampling = {"temperature": sp.get("temperature", 1.0), "top_p": sp.get("top_p", 1.0)}
    if (sp.get("top_k") or -1) > 0:
        sampling["top_k"] = sp["top_k"]
    be = _MilesBackend(state.tokenizer, url, sampling)
    attach_lps = bool(getattr(args, "use_tis", False) or getattr(args, "get_mismatch_metrics", False))
    split = meta.get("split") or ("heldout" if input.evaluation else "train")
    episode_id = f"{split}:{rec['id']}:{seed.group_index}"
    rollout_id = meta.get("_eval_rollout_id", getattr(args, "alchemy_current_rollout_id", None))

    grid = OE.Grid(rec["walls"])
    len0, opt = int(rec["len0"]), int(rec["oracle_len"])
    best_len, best_path = len0, {tuple(v) for v in rec["start"]}
    prev = None
    memory = ""
    level_prev = 0.0
    samples: list[Sample] = []
    write_points: list[dict] = []
    summaries: list[str] = []
    episodes: list[dict] = []
    act_full: list[dict] = []  # decoded full ACT context per episode (thinking included), saved next to the trajectory
    task_rewards: list[float] = []
    levels: list[float] = []
    t_start = time.time()
    try:
        for k in range(cfg.turns):
            if best_len >= opt:
                break
            shown = best_len
            summary = OE.last_turn_summary(*prev) if prev else None
            prompt = OE.build_prompt(grid, best_path, best_len, turn=k + 1, total_turns=cfg.turns, last_summary=summary, max_submits=cfg.max_submits)
            prompt = OE.prompts.act_prompt_with_memory(memory, prompt)
            be.reset()
            res = await OE.run_turn(be, cfg, rec, set(best_path), shown, prompt, key=0)
            ep = res.episode
            if ep.best_len is not None and ep.best_len > best_len:
                best_len, best_path = ep.best_len, ep.best_path
            level = (best_len - len0) / max(1, opt - len0)
            gain = level - level_prev
            reward = level if cfg.task_reward == "level" else gain
            task_rewards.append(reward)
            levels.append(level)
            outcome = {
                "trial_pos": k,
                "reward": reward,
                "level": level,
                "gain": gain,
                "success": bool(ep.best_len is not None and ep.best_len > shown),
                "shown_len": shown,
                "best_len": ep.best_len,
                "chain_best_len": best_len,
                "end": ep.end,
                "n_calls": ep.n_calls,
                "ctx_tokens": res.ctx_tokens,
            }
            act_sample = _pack_act_sample(be, seed, k, attach_lps)
            if act_sample is not None and not input.evaluation:
                act_sample.metadata["overlong_pre_truncate"] = len(act_sample.tokens) > int(args.seq_length)
                kept = truncate_samples_by_total_tokens([act_sample], int(args.seq_length), state.tokenizer)
                act_sample = kept[0] if kept else None
            if act_sample is not None:
                act_sample.reward = reward
                act_sample.metadata = {
                    **{k2: v for k2, v in meta.items() if k2 != "grid"},
                    **act_sample.metadata,
                    "episode_id": episode_id,
                    "grid_id": rec["id"],
                    "kind": rec.get("kind"),
                    **outcome,
                }
                samples.append(act_sample)

            # WRITE (runs after every executed episode, so each ACT episode has a memory delta to judge)
            memory_in = memory
            be.reset()
            memory, w_out, w_finish, _ = await OE.write_memory(be, cfg, memory_in, res.writer_transcript, key=0)
            summaries.append(memory)
            write_sample = _pack_write_sample(be, seed, k)
            if write_sample is not None and not input.evaluation:
                write_sample.metadata["overlong_pre_truncate"] = len(write_sample.tokens) > int(args.seq_length)
                kept = truncate_samples_by_total_tokens([write_sample], int(args.seq_length), state.tokenizer)
                if kept:
                    write_points.append({"k": k, "sample": kept[0], "memory": memory, "previous": memory_in})
            act_full.append({"trial_pos": k, "ctx_tokens": res.ctx_tokens, "text": res.transcript_text})
            episodes.append({**outcome, "memory_in": memory_in, "memory_out": memory, "write_finish": w_finish, "write_tokens": w_out, "writer_transcript": res.writer_transcript})
            prev = (ep.best_len, shown)
            level_prev = level
            print(f"[gridpath_progress] {episode_id}#{seed.index} ep {k + 1}/{cfg.turns} end={ep.end} ctx={res.ctx_tokens} "
                  f"calls={ep.n_calls} submits={sum(not s.implicit for s in ep.submissions)} best={best_len}/{opt} "
                  f"reward={reward:.3f} write={w_out}/{w_finish} t={time.time() - t_start:.0f}s", flush=True)
    except Exception as exc:  # one broken stream must not kill the training job (codebase_adaption behaviour)
        import traceback

        print(f"[gridpath_rollout] STREAM ABORTED {episode_id}: {exc}\n{traceback.format_exc()}", flush=True)

    n_run = len(task_rewards)
    done_early = best_len >= opt and n_run < cfg.turns
    # skipped episodes after the optimum: level 1 in the WRITE windows; in the ACT groups of their positions, the
    # reward they would have earned (gain 0 / level 1), as virtual group members without samples
    skipped_act = 1.0 if cfg.task_reward == "level" else 0.0
    full = task_rewards + [skipped_act] * (cfg.turns - n_run) if done_early else list(task_rewards)
    level_seq = levels + [1.0] * (cfg.turns - n_run) if done_early else list(levels)
    if done_early and not input.evaluation:
        virtual = {str(k): skipped_act for k in range(n_run, cfg.turns)}
        for s in samples:
            s.metadata = {**(s.metadata or {}), "virtual_act": virtual, "stream_uid": f"{seed.group_index}:{seed.index}"}

    if not input.evaluation and write_points:
        from examples.codebase_adaption.codebase_advantage import gated_windowed_rewards

        fmt = {wp["k"]: memory_format_ok(wp["memory"], wp["previous"]) for wp in write_points}
        w_rewards = gated_windowed_rewards(level_seq, fmt, window=cfg.write_window, bonus=cfg.write_bonus)
        for wp in write_points:
            k = wp["k"]
            if k not in w_rewards or k + 1 >= n_run:  # no executed downstream episode: not trained
                continue
            s = wp["sample"]
            s.reward = float(w_rewards[k])
            s.metadata = {
                **{k2: v for k2, v in meta.items() if k2 != "grid"},
                **s.metadata,
                **({"virtual_act": virtual, "stream_uid": f"{seed.group_index}:{seed.index}"} if done_early else {}),
                "episode_id": episode_id,
                "grid_id": rec["id"],
                "kind": rec.get("kind"),
                "downstream_trial_pos": k + 1,
                "write_signal": "format_gated_windowed",
                "format_ok": bool(fmt[k]),
            }
            samples.append(s)

    explore = {}
    if not input.evaluation and summaries:
        from examples.codebase_adaption.codebase_advantage import explore_beta

        if explore_beta(args) > 0:
            from examples.gridpath.gridpath_judge import judge_explore

            prevs = [""] + summaries[:-1]
            results = await asyncio.gather(*[judge_explore(prevs[k], summaries[k]) for k in range(len(summaries))])
            explore = {k: r for k, r in enumerate(results) if r is not None}
            if len(explore) < len(summaries):
                print(f"[gridpath_judge] WARNING stream {episode_id}: judge coverage {len(explore)}/{len(summaries)}", flush=True)
            for s in samples:
                md = s.metadata or {}
                r = explore.get(md.get("trial_pos")) if md.get("phase") == "act" else None
                if r is not None:
                    md["explore_score"] = r["explore_score"]
                    md["explore_dims"] = {d: r[d] for d in _DIMS}

    stream = {"grid_id": rec["id"], "kind": rec.get("kind"), "len0": len0, "oracle_len": opt, "turns": cfg.turns, "episodes_run": n_run, "final_len": best_len, "final_level": (best_len - len0) / max(1, opt - len0), "task_rewards": full, "levels": level_seq}
    for s in samples:
        s.metadata = {**(s.metadata or {}), "gridpath_stream": stream}
    _write_trajectory(
        {
            "episode_id": episode_id,
            "group_index": seed.group_index,
            "index": seed.index,
            "rollout_id": rollout_id,
            "evaluation": bool(input.evaluation),
            "config": vars(cfg),
            "stream": stream,
            "episodes": episodes,
            "write_rewards": {str(s.metadata["downstream_trial_pos"] - 1): s.reward for s in samples if (s.metadata or {}).get("phase") == "write"},
            "act_explore": explore,
            "seconds": round(time.time() - t_start, 1),
            "act_full": act_full,
        }
    )
    return GenerateFnOutput(samples=samples)
