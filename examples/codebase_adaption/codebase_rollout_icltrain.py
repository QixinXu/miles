"""No-memory ICL training rollout (2026-11-01, user-specified control arm for co-train).

Same episodes, ACT loop and reward as co-train (codebase_rollout.generate with
CODEBASE_ACT_THINKING=1), but there is no memory and no WRITE: after an instance
ends, the model moves straight on to the next one and the previous instances'
trajectories stay in context, like the in-context-learning eval.

Context management (FIFO, at instance boundaries only):
  * History = the finished instances of this episode, each as its visible chat
    (user prompts, FEEDBACK messages, visible assistant answers, final FEEDBACK
    with the grading result). Thinking is NOT kept in history.
  * Before an instance starts, whole instances are evicted oldest-first until
    history_tokens + CODEBASE_ICL_RESERVE_TOKENS <= CODEBASE_ICL_MAX_TOKENS.
  * Within an instance the token context is append-only (thinking kept), exactly
    like co-train, so one instance = one training sample whose prompt is the kept
    history (loss mask 0) and whose response is this instance's turns.
  * An instance that grows past the budget is not evicted mid-way; its sample is
    tail-truncated to --seq-length, the same treatment co-train applies at 20480.

Advantage/grouping are unchanged (("act", group_index, trial_pos) groups across
the n_samples rollouts of an episode). Selected by
run_codebase_adaption_qwen3.5_4B_icl.sh; codebase_rollout.py is untouched.
"""

from __future__ import annotations

import asyncio
import os
from copy import deepcopy
from typing import Any

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.openai_endpoint_utils import truncate_samples_by_total_tokens

from examples.codebase_adaption import codebase_rollout as cr
from examples.codebase_adaption.prompts import build_act_user_content
from examples.codebase_adaption.schedule import EpisodeOrder, build_episode_order


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _history_tokens(state, history: list[dict], first_user: str) -> tuple[list[int], int]:
    """Prompt ids for (history + first user turn) and the tokens history adds to it."""
    cur = [{"role": "user", "content": first_user}]
    msgs = [m for block in history for m in block["messages"]] + cur
    ids = cr._encode_prompt(state, msgs, enable_thinking=True)
    if not history:
        return ids, 0
    return ids, len(ids) - len(cr._encode_prompt(state, cur, enable_thinking=True))


def _fifo_prompt(state, history: list[dict], first_user: str, *, max_tokens: int, reserve: int):
    """Evict whole instances oldest-first until history + reserve fits max_tokens."""
    evicted: list[int] = []
    while True:
        ids, hist_tokens = _history_tokens(state, history, first_user)
        if not history or hist_tokens + reserve <= max_tokens:
            return ids, hist_tokens, evicted
        evicted.append(int(history.pop(0)["trial_pos"]))


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args, state, seed = input.args, input.state, input.sample
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    sampling_params = deepcopy(input.sampling_params)
    if not cr._act_thinking_enabled():
        raise ValueError("codebase_rollout_icltrain requires CODEBASE_ACT_THINKING=1 (co-train ACT setup)")
    icl_max = cr._int_env_or_arg("CODEBASE_ICL_MAX_TOKENS", args, "codebase_icl_max_tokens", 65536)
    icl_reserve = cr._int_env_or_arg("CODEBASE_ICL_RESERVE_TOKENS", args, "codebase_icl_reserve_tokens", 32768)
    if icl_reserve >= icl_max:
        raise ValueError(f"CODEBASE_ICL_RESERVE_TOKENS ({icl_reserve}) must be < CODEBASE_ICL_MAX_TOKENS ({icl_max})")

    meta = seed.metadata or {}
    rollout_id = meta.get("_eval_rollout_id", getattr(args, "alchemy_current_rollout_id", None))
    eval_dataset_name = meta.get("_eval_dataset_name")
    split = meta.get("split") or getattr(args, "codebase_split", "train")
    order_rank = meta.get("order_rank")
    if order_rank is not None:
        shuffle_seed = int(order_rank)
    elif meta.get("shuffle_seed") is not None:
        shuffle_seed = int(meta["shuffle_seed"])
    else:
        shuffle_seed = int(getattr(args, "codebase_shuffle_seed_offset", 0)) + int(seed.group_index)
    meta_ids = meta.get("instance_ids")
    meta_labels = meta.get("stage_labels")
    if meta_ids and meta_labels:
        order = EpisodeOrder(instance_ids=list(meta_ids), stage_labels=list(meta_labels))
    else:
        order = build_episode_order(
            split=split,
            shuffle_seed=shuffle_seed,
            order_rank=None if order_rank is None else int(order_rank),
        )
    baselines = cr._load_baselines(args)

    task = cr._make_task(args, split, order.instance_ids, order.stage_labels, task_family=meta.get("task_family"))
    query = await asyncio.to_thread(task.reset)
    samples = []
    outcomes: list[dict[str, Any]] = []
    trials: list[dict[str, Any]] = []
    history: list[dict] = []  # finished instances still in context, oldest first
    episode_id = f"{split}:{shuffle_seed}:{seed.group_index}"
    max_steps_per_issue = cr._int_env_or_arg("CODEBASE_MAX_STEPS_PER_ISSUE", args, "codebase_max_steps_per_issue", 40)
    instance_cap = cr._int_env_or_arg("CODEBASE_NUM_ACTS_CAP", args, "codebase_num_acts_cap", 0)
    mb_feedback = _env_on("CODEBASE_MULTIBLOCK_FEEDBACK")

    try:
        while query is not None:
            if instance_cap and len(outcomes) >= instance_cap:
                break
            trial_pos = int((query.metadata or {}).get("active_issue_index", len(outcomes)))
            instance_id = str(query.instance_id)
            block: list[dict[str, str]] = []  # this instance's visible chat, for later history
            transcript: list[dict[str, Any]] = []
            feedback_text = None
            done = False
            step_result = None
            step_budget_exhausted = False
            act_ctx = None
            icl_info: dict[str, Any] = {}

            for turn_idx in range(max_steps_per_issue):
                pending_user: list[str] = []
                if feedback_text:
                    fb = f"FEEDBACK: {feedback_text.strip()}"
                    block.append({"role": "user", "content": fb})
                    pending_user.append(fb)
                user_content = build_act_user_content(memory="", query_prompt=query.prompt, include_memory=False)
                turns_left = max_steps_per_issue - turn_idx
                user_content = (
                    f"{user_content}\n\n"
                    f"[Budget] You have {turns_left} of {max_steps_per_issue} turns remaining for this "
                    f"{getattr(task, 'PROMPT_UNIT', 'issue')}."
                )
                block.append({"role": "user", "content": user_content})
                pending_user.append(user_content)

                if act_ctx is None:
                    prompt0, hist_tokens, evicted = _fifo_prompt(
                        state, history, user_content, max_tokens=icl_max, reserve=icl_reserve
                    )
                    act_ctx = cr._ActTokenCtx(state.tokenizer, prompt0)
                    icl_info = {
                        "history_trial_pos": [int(b["trial_pos"]) for b in history],
                        "history_tokens": int(hist_tokens),
                        "evicted_trial_pos": evicted,
                        "prompt_tokens": len(prompt0),
                    }
                else:
                    act_ctx.add_user(pending_user)
                prompt_ids = act_ctx.ids
                act_text, resp_ids, resp_lps, act_finish = await cr._infer(
                    url, prompt_ids, cr._structured_act_params(sampling_params, query)
                )
                clean_act = cr._strip_special(act_text)
                act_ctx.add_model(resp_ids, resp_lps)
                act_think_text, act_visible = cr._split_think(clean_act)
                action = cr._response_from_text(query, act_visible)
                response = cr._clbench_response(action, {"raw_response": clean_act, "finish": act_finish})
                block.append({"role": "assistant", "content": act_visible})

                step_result = await asyncio.to_thread(task.step, response)
                obs = step_result.observation
                transcript.append(
                    {
                        "step": len(transcript),
                        "trial_pos": trial_pos,
                        "instance_id": instance_id,
                        "memory_in": None,
                        "user": user_content,
                        "assistant": act_visible,
                        "assistant_think": act_think_text,
                        "assistant_context": None,
                        "action": cr._jsonable(action),
                        "act_finish": act_finish,
                        "context_tokens": len(prompt_ids),
                        "truncated_messages": 0,
                        "observation": obs.content,
                        "observation_metadata": cr._jsonable(obs.metadata),
                        "instance_complete": bool(obs.instance_complete),
                    }
                )
                if step_result.done or obs.instance_complete:
                    done = step_result.done
                    break
                if step_result.next_query is None:
                    done = True
                    break
                feedback_text = obs.content
                n_blocks = len(cr._BASH_BLOCK_RE.findall(act_visible or ""))
                if not str(getattr(action, "command", "") or "").strip():
                    if mb_feedback and n_blocks >= 2:
                        note = (
                            f"Your previous response contained {n_blocks} ```bash code blocks; "
                            "exactly ONE is required, so no command was executed. "
                            "Reply with a single ```bash block containing one command."
                        )
                    else:
                        note = "No complete ```bash code block was found in your previous response."
                    if act_finish == "length":
                        note += (
                            f" It may have been cut off by the "
                            f"{sampling_params.get('max_new_tokens', 'response')}-token response limit."
                        )
                    feedback_text = f"{obs.content}\n{note}"
                query = step_result.next_query
            else:
                step_budget_exhausted = True

            if (
                step_budget_exhausted
                and step_result is not None
                and not step_result.done
                and not step_result.observation.instance_complete
            ):
                step_result = cr._force_complete_current_issue(task, max_steps_per_issue=max_steps_per_issue)
                done = step_result.done

            # The grading result closes this instance's history block (the next instance sees it).
            final_feedback = ""
            if step_result is not None and getattr(step_result, "observation", None) is not None:
                final_feedback = (step_result.observation.content or "").strip()
            if final_feedback:
                block.append({"role": "user", "content": f"FEEDBACK: {final_feedback}"})

            act_sample = cr._pack_act_token_sample(seed, act_ctx, trial_pos, args) if act_ctx is not None else None
            if act_sample is not None and not input.evaluation:
                act_sample.metadata = {
                    **(act_sample.metadata or {}),
                    "overlong_pre_truncate": len(act_sample.tokens) > int(args.seq_length),
                }
                kept = truncate_samples_by_total_tokens([act_sample], int(args.seq_length), state.tokenizer)
                act_sample = kept[0] if kept else None

            # Reward: identical to codebase_rollout.generate.
            if step_result is not None and step_result.instance_outcome is not None:
                outcome_obj = step_result.instance_outcome
                reward = float(outcome_obj.reward)
                if not input.evaluation and bool(getattr(outcome_obj, "success", False)):
                    turns_used = max(1, min(len(transcript), max_steps_per_issue))
                    grace = int(os.environ.get("CODEBASE_STEP_GRACE", "0") or 0)
                    regret = max(0, turns_used - 1 - grace)
                    reward = round(1.0 - regret / max_steps_per_issue, 4)
                baseline = float(baselines.get(outcome_obj.instance_id, 0.0))
                outcome = {
                    "instance_id": outcome_obj.instance_id,
                    "reward": reward,
                    "baseline_reward": baseline,
                    "gain": reward - baseline,
                    "success": outcome_obj.success,
                    "steps": (outcome_obj.metadata or {}).get("steps"),
                    "turns": len(transcript),
                    "eval_status": (outcome_obj.metadata or {}).get("eval_status"),
                    "trial_pos": trial_pos,
                }
            else:
                reward = 0.0
                outcome = {
                    "instance_id": instance_id,
                    "reward": 0.0,
                    "baseline_reward": baselines.get(instance_id, 0.0),
                    "gain": -baselines.get(instance_id, 0.0),
                    "turns": len(transcript),
                    "trial_pos": trial_pos,
                }

            if act_sample is not None:
                act_sample.reward = reward
                act_sample.metadata = {
                    **meta,
                    **(act_sample.metadata or {}),
                    "episode_id": episode_id,
                    "no_memory": True,
                    "icl_history_n": len(icl_info.get("history_trial_pos", [])),
                    "icl_history_tokens": icl_info.get("history_tokens", 0),
                    **outcome,
                }
                samples.append(act_sample)
            outcomes.append(outcome)
            trials.append(
                {
                    "trial_pos": trial_pos,
                    "instance_id": instance_id,
                    "stage": order.stage_labels[trial_pos] if trial_pos < len(order.stage_labels) else None,
                    "memory_in": None,
                    "icl": icl_info,
                    "turns": transcript,
                    "outcome": outcome,
                    "write": None,
                }
            )
            history.append({"trial_pos": trial_pos, "messages": block})
            if done or step_result is None or step_result.next_query is None:
                break
            query = step_result.next_query
    except Exception as episode_exc:
        # Same fault isolation as codebase_rollout.generate: keep finished instances' samples.
        import traceback as _tb

        _loc = locals()
        _iid = str(_loc.get("instance_id", "?"))
        print(
            f"[codebase_rollout_icltrain] EPISODE ABORTED by exception (episode_id={episode_id}, "
            f"instance={_iid}): {episode_exc}\n" + _tb.format_exc(),
            flush=True,
        )
        try:
            outcomes.append(
                {
                    "instance_id": _iid,
                    "reward": 0.0,
                    "baseline_reward": baselines.get(_iid, 0.0),
                    "gain": -baselines.get(_iid, 0.0),
                    "success": False,
                    "turns": len(_loc.get("transcript") or []),
                    "trial_pos": int(_loc.get("trial_pos", len(outcomes))),
                    "eval_status": "env_error",
                }
            )
        except Exception:
            pass
    finally:
        try:
            task._cleanup_container()
        except Exception:
            pass

    for sample in samples:
        sample.metadata = {
            **(sample.metadata or {}),
            "codebase_episode": {
                "split": split,
                "shuffle_seed": shuffle_seed,
                "order_rank": order_rank,
                "instance_ids": order.instance_ids,
                "outcomes": outcomes,
            },
        }
    cr._write_trajectory(
        {
            "episode_id": episode_id,
            "group_index": seed.group_index,
            "index": seed.index,
            "rollout_id": rollout_id,
            "eval_dataset_name": eval_dataset_name,
            "evaluation": bool(input.evaluation),
            "no_memory": True,
            "icl_train": True,
            "split": split,
            "shuffle_seed": shuffle_seed,
            "order_rank": order_rank,
            "instance_ids": order.instance_ids,
            "stage_labels": order.stage_labels,
            "max_steps_per_issue": max_steps_per_issue,
            "instance_cap": instance_cap,
            "context_max_tokens": icl_max,
            "context_reserve_tokens": icl_reserve,
            "context_truncation_count": sum(len((t.get("icl") or {}).get("evicted_trial_pos", [])) for t in trials),
            "outcomes": outcomes,
            "summaries": [],
            "write_audit": [],
            "trials": trials,
            "act_explore": {},
            "task_family": meta.get("task_family"),
            "agentcl": meta.get("agentcl"),
            "initial_memory": None,
            "skip_write": True,
        }
    )
    return GenerateFnOutput(samples=samples)
