"""Advantage post-processing for ProgramBench recursive RIME.

Supports two ACT advantage modes via PB_ACT_ADV_MODE (default "abs_gain"):
  - "abs_gain" (default): avoids cross-level sibling normalization bias on ACT task reward by
    using scaled absolute test-pass gain directly, with an explicit penalty only when an episode
    fails to produce a valid compiled submission (valid_submit is False):
        gain > 0                      -> +PB_ACT_GAIN_SCALE * gain       (default scale = 3.0)
        gain <= 0 & valid_submit      ->  PB_ACT_VALID_NO_IMPROVE        (default 0.0)
        gain <= 0 & not valid_submit  ->  PB_ACT_INVALID_PENALTY         (default -0.3)
    ACT exploration shaping (+ beta * norm(explore_score)) and WRITE advantages (stock GRPO
    group normalization over gated_windowed improvement rewards) are preserved unchanged.
  - "grpo": stock per-position GRPO group normalization over sibling streams, folding streams
    that stopped early at 100% pass rate into later ACT groups' (mean, std) via metadata
    virtual_act (0.0 under gain reward, 1.0 under level reward) without producing samples.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

from examples.codebase_adaption.codebase_advantage import _group_key
from examples.codebase_adaption.codebase_advantage import reward_post_process as _codebase_reward_post_process

_VALID_ACT_MODES = {"grpo", "abs_gain"}


def act_adv_mode() -> str:
    raw = os.environ.get("PB_ACT_ADV_MODE", "").strip().lower()
    mode = raw or "abs_gain"
    if mode not in _VALID_ACT_MODES:
        raise ValueError(f"PB_ACT_ADV_MODE must be one of {sorted(_VALID_ACT_MODES)}, got {mode!r}")
    return mode


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def abs_gain_params() -> tuple[float, float, float]:
    """Return (scale, valid_no_improve, invalid_penalty) for abs_gain mode."""
    return (
        _env_float("PB_ACT_GAIN_SCALE", 3.0),
        _env_float("PB_ACT_VALID_NO_IMPROVE", 0.0),
        _env_float("PB_ACT_INVALID_PENALTY", -0.3),
    )


def is_valid_submit(metadata: dict[str, Any] | None) -> bool:
    """Return True if the ACT episode produced a valid compiled submission.

    Checks ``valid_submit`` first; falls back to ``compile_ok`` for backwards compatibility.
    """
    md = metadata or {}
    if md.get("valid_submit") is not None:
        return bool(md["valid_submit"])
    return bool(md.get("compile_ok", False))


def abs_gain_task_advantage(reward: float, metadata: dict[str, Any] | None) -> tuple[float, str]:
    """Compute the ACT task advantage scalar and bucket label ('pos' | 'valid0' | 'invalid')."""
    scale, valid_no_improve, invalid_penalty = abs_gain_params()
    r = float(reward or 0.0)
    if r > 0.0:
        return scale * r, "pos"
    if is_valid_submit(metadata):
        return valid_no_improve, "valid0"
    return invalid_penalty, "invalid"


def _stats(vals: list[float], std_norm: bool) -> tuple[float, float]:
    n = len(vals)
    mean = sum(vals) / n
    denom = 1.0
    if std_norm and n > 1:
        var = sum((v - mean) ** 2 for v in vals) / n
        denom = (var**0.5) + 1e-6
    return mean, denom


def _apply_abs_gain(args, samples, raw_rewards: list[float], advantages: list[float]) -> list[float]:
    """Replace only the ACT task-advantage component with scaled absolute gain + invalid penalty.

    The exploration shaping term (beta * standardized explore_score) added by
    _codebase_reward_post_process and all WRITE advantages are left untouched.
    """
    scale, valid_no_improve, invalid_penalty = abs_gain_params()
    std_norm = getattr(args, "grpo_std_normalization", True)

    act_groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        key = _group_key(s)
        if key[0] == "act":
            act_groups[key].append(i)

    counts = {"pos": 0, "valid0": 0, "invalid": 0}
    task_advs: list[float] = []
    for _key, idxs in act_groups.items():
        vals = [raw_rewards[i] for i in idxs]
        old_mean, old_denom = _stats(vals, std_norm)
        for i in idxs:
            r = raw_rewards[i]
            new_task, bucket = abs_gain_task_advantage(r, samples[i].metadata)
            counts[bucket] += 1
            old_task = (r - old_mean) / old_denom
            advantages[i] += new_task - old_task
            task_advs.append(new_task)

    if task_advs:
        mean_t = sum(task_advs) / len(task_advs)
        print(
            f"[programbench_advantage] mode=abs_gain scale={scale:g} "
            f"valid_no_improve={valid_no_improve:g} invalid_penalty={invalid_penalty:g} | "
            f"ACT n={len(task_advs)} (pos={counts['pos']} valid0={counts['valid0']} "
            f"invalid={counts['invalid']}) mean_task_adv={mean_t:+.4f}",
            flush=True,
        )
    return advantages


def reward_post_process(args, samples):
    """args, flat list[Sample] -> (raw_rewards, advantages)."""
    mode = act_adv_mode()
    raw_rewards, advantages = _codebase_reward_post_process(args, samples)
    if mode == "abs_gain":
        return raw_rewards, _apply_abs_gain(args, samples, raw_rewards, advantages)

    # Stock GRPO mode: fold stopped-at-optimum streams into later ACT groups' (mean, std).
    virtual: dict[tuple, dict] = defaultdict(dict)
    for s in samples:
        md = s.metadata or {}
        for k, v in (md.get("virtual_act") or {}).items():
            virtual[(s.group_index, int(k))][md.get("stream_uid")] = float(v)
    if not virtual:
        return raw_rewards, advantages
    std_norm = getattr(args, "grpo_std_normalization", True)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        key = _group_key(s)
        if key[0] == "act":
            groups[key].append(i)
    touched = n_virtual = 0
    for key, idxs in groups.items():
        extra = list(virtual.get((key[1], key[2]), {}).values())
        if not extra:
            continue
        vals = [raw_rewards[i] for i in idxs]
        old_mean, old_denom = _stats(vals, std_norm)
        new_mean, new_denom = _stats(vals + extra, std_norm)
        for i in idxs:
            advantages[i] += (raw_rewards[i] - new_mean) / new_denom - (raw_rewards[i] - old_mean) / old_denom
        touched += 1
        n_virtual += len(extra)
    print(
        f"[programbench_advantage] ACT groups with stopped streams: {touched}, virtual members {n_virtual}",
        flush=True,
    )
    return raw_rewards, advantages
