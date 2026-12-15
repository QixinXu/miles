"""GRPO advantages for gridpath: codebase_adaption's reward_post_process, plus gridpath-specific options.

ACT advantage modes (controlled by env GRIDPATH_ACT_ADV_MODE, default "grpo"):
  - "grpo" (default): stock per-position GRPO group normalization over sibling streams, adjusted so streams
    that stopped early at the optimum still join later ACT groups' (mean, std) via metadata virtual_act
    (0 under gain reward, 1 under level), without producing samples (user 2026-11-25).
  - "abs_gain" (opt-in, 2026-12-13): avoids cross-level sibling normalization bias on ACT task reward by
    using scaled absolute gain directly, with an optional penalty only when an episode fails to submit any
    valid path (best_len is None):
        gain > 0                  -> +GRIDPATH_ACT_GAIN_SCALE * gain       (default scale = 3.0)
        gain <= 0 & valid submit  ->  GRIDPATH_ACT_VALID_NO_IMPROVE        (default 0.0)
        gain <= 0 & no valid sub  ->  GRIDPATH_ACT_INVALID_PENALTY         (default -0.3)
    ACT exploration shaping (+ beta * norm(explore_score)) and WRITE advantages (stock GRPO group
    normalization over gated_windowed improvement rewards) are preserved unchanged in both modes.
"""

from __future__ import annotations

import os
from collections import defaultdict

from examples.codebase_adaption.codebase_advantage import _group_key
from examples.codebase_adaption.codebase_advantage import reward_post_process as _codebase_reward_post_process

_VALID_ACT_MODES = {"grpo", "abs_gain"}


def act_adv_mode() -> str:
    raw = os.environ.get("GRIDPATH_ACT_ADV_MODE", "").strip().lower()
    mode = raw or "grpo"
    if mode not in _VALID_ACT_MODES:
        raise ValueError(f"GRIDPATH_ACT_ADV_MODE must be one of {sorted(_VALID_ACT_MODES)}, got {mode!r}")
    return mode


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _stats(vals: list[float], std_norm: bool) -> tuple[float, float]:
    n = len(vals)
    mean = sum(vals) / n
    denom = 1.0
    if std_norm and n > 1:
        var = sum((v - mean) ** 2 for v in vals) / n
        denom = (var**0.5) + 1e-6
    return mean, denom


def _apply_abs_gain(args, samples, raw_rewards: list[float], advantages: list[float]) -> list[float]:
    """Replace only the ACT task-advantage component with scaled absolute gain + invalid-submit penalty.

    The exploration shaping term (beta * standardized explore_score) added by _codebase_reward_post_process
    and all WRITE advantages are left untouched.
    """
    scale = _env_float("GRIDPATH_ACT_GAIN_SCALE", 3.0)
    invalid_penalty = _env_float("GRIDPATH_ACT_INVALID_PENALTY", -0.3)
    valid_no_improve = _env_float("GRIDPATH_ACT_VALID_NO_IMPROVE", 0.0)
    std_norm = getattr(args, "grpo_std_normalization", True)

    act_groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        key = _group_key(s)
        if key[0] == "act":
            act_groups[key].append(i)

    n_pos = n_valid0 = n_invalid = 0
    task_advs: list[float] = []
    for _key, idxs in act_groups.items():
        vals = [raw_rewards[i] for i in idxs]
        old_mean, old_denom = _stats(vals, std_norm)
        for i in idxs:
            md = samples[i].metadata or {}
            r = raw_rewards[i]
            if r > 0.0:
                new_task = scale * r
                n_pos += 1
            elif md.get("best_len") is not None:
                new_task = valid_no_improve
                n_valid0 += 1
            else:
                new_task = invalid_penalty
                n_invalid += 1
            old_task = (r - old_mean) / old_denom
            advantages[i] += new_task - old_task
            task_advs.append(new_task)

    if task_advs:
        mean_t = sum(task_advs) / len(task_advs)
        print(
            f"[gridpath_advantage] mode=abs_gain scale={scale:g} valid_no_improve={valid_no_improve:g} "
            f"invalid_penalty={invalid_penalty:g} | ACT n={len(task_advs)} "
            f"(pos={n_pos} valid0={n_valid0} invalid={n_invalid}) mean_task_adv={mean_t:+.4f}",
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
    virtual: dict[tuple, dict] = defaultdict(dict)  # (group_index, trial_pos) -> {stream_uid: reward}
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
    print(f"[gridpath_advantage] ACT groups with stopped streams: {touched}, virtual members {n_virtual}", flush=True)
    return raw_rewards, advantages
