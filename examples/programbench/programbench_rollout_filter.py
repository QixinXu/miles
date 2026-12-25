"""Zero-gradient group filtering aware of ProgramBench's abs_gain ACT advantage mode.

Unlike stock GRPO (where identical rewards within a sibling group always produce zero
advantage), abs_gain does NOT subtract the group mean from ACT task advantages:
  - A group where all siblings failed to compile (task_adv = -0.3) carries real negative
    gradient and must be kept.
  - A group where all siblings made positive gain (task_adv = +scale * gain) carries real
    positive gradient and must be kept.
  - A group where all siblings have task_adv == 0 (valid_no_improve == 0) is only kept if
    exploration shaping is active and explore_score has non-zero spread across the group.

WRITE groups always use stock GRPO, so they continue to be dropped whenever their raw
rewards are constant within the group.
"""

from __future__ import annotations

import os
from argparse import Namespace
from typing import Any

from examples.codebase_adaption import codebase_rollout_filter as _crf
from examples.codebase_adaption.codebase_advantage import _group_key, explore_beta
from examples.programbench.programbench_advantage import abs_gain_task_advantage, act_adv_mode

_EPS = 1e-8


def _act_group_has_signal(members: list, *, mode: str, explore_on: bool) -> bool:
    if len(members) < 2:
        if mode == "abs_gain" and members:
            adv, _ = abs_gain_task_advantage(float(members[0].reward or 0.0), members[0].metadata)
            return abs(adv) > _EPS
        return True

    if mode == "abs_gain":
        task_advs = [abs_gain_task_advantage(float(m.reward or 0.0), m.metadata)[0] for m in members]
        if any(abs(a) > _EPS for a in task_advs) or (max(task_advs) - min(task_advs)) > _EPS:
            return True
    else:
        rewards = [float(m.reward or 0.0) for m in members]
        if (max(rewards) - min(rewards)) > _EPS:
            return True

    if explore_on:
        evs = [
            float(v)
            for v in ((m.metadata or {}).get("explore_score") for m in members)
            if v is not None
        ]
        if len(evs) >= 2 and (max(evs) - min(evs)) > _EPS:
            return True
    return False


def drop_zero_std_groups(samples: list, evaluation: bool, min_keep: int = 0) -> list:
    if evaluation:
        return samples
    samples = _crf._drop_broken_samples(samples)
    _crf.last_prefilter_stats = _crf._compute_prefilter_stats(samples)
    if os.environ.get("CODEBASE_DROP_ZERO_STD_GROUPS", "0") != "1":
        return samples

    flat = [s for s in _crf._iter_samples(samples) if hasattr(s, "reward")]
    groups: dict[Any, list] = {}
    for s in flat:
        groups.setdefault(_group_key(s), []).append(s)

    mode = act_adv_mode()
    explore_on = explore_beta(None) > 0
    drop_ids: set = set()
    n_drop_act = n_drop_write = 0

    for key, members in groups.items():
        if key[0] == "act":
            if _act_group_has_signal(members, mode=mode, explore_on=explore_on):
                continue
            n_drop_act += 1
        else:
            rewards = [float(m.reward or 0.0) for m in members]
            if len(members) < 2 or (max(rewards) - min(rewards)) > _EPS:
                continue
            n_drop_write += 1
        for m in members:
            drop_ids.add(id(m))

    if not drop_ids:
        _crf.last_dropped_frac = 0.0
        print(f"[pb_filter] mode={mode} groups={len(groups)} all informative, nothing dropped", flush=True)
        return samples
    if len(drop_ids) >= len(flat):
        _crf.last_dropped_frac = 1.0
        print(
            f"[pb_filter] WARNING mode={mode}: all {len(groups)} groups carry zero signal, "
            "skipping filter to preserve the batch",
            flush=True,
        )
        return samples
    if min_keep > 0 and len(flat) - len(drop_ids) < min_keep:
        _crf.last_dropped_frac = (len(groups) - 1) / len(groups) if len(groups) > 1 else 1.0
        print(
            f"[pb_filter] WARNING mode={mode}: only {len(flat) - len(drop_ids)} samples would survive "
            f"(< min_keep {min_keep}), skipping filter to preserve the batch",
            flush=True,
        )
        return samples

    filtered = _crf._filter_tree(samples, drop_ids)
    n_groups_dropped = n_drop_act + n_drop_write
    _crf.last_dropped_frac = n_groups_dropped / len(groups)
    print(
        f"[pb_filter] mode={mode} dropped {n_groups_dropped}/{len(groups)} groups "
        f"(act {n_drop_act}, write {n_drop_write}) | samples {len(flat)} -> {len(flat) - len(drop_ids)}",
        flush=True,
    )
    return filtered


def generate_rollout(args: Namespace, rollout_id: int, data_source: Any, evaluation: bool = False):
    from miles.rollout.base_types import RolloutFnTrainOutput
    from miles.rollout.sglang_rollout import generate_rollout as base_generate_rollout

    output = base_generate_rollout(args, rollout_id, data_source, evaluation=evaluation)
    if isinstance(output, RolloutFnTrainOutput):
        min_keep = int(getattr(args, "global_batch_size", 0) or 0)
        output = RolloutFnTrainOutput(
            samples=drop_zero_std_groups(output.samples, evaluation, min_keep=min_keep),
            metrics=output.metrics,
        )
    return output
