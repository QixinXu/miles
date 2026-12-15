"""Rollout metrics for RIME on gridpath.

Training rollouts: the codebase_adaption metrics (codebase_metrics.log_rollout_data: ACT/WRITE rewards,
per-position curves, zero-std groups, explore judge stats) apply unchanged because the gridpath samples
carry the same metadata (phase, trial_pos, reward, success, gain, explore_score). On top of that, stream
metrics (final level = (final length - start) / (optimum - start), reached-optimum rate, by start kind).

Eval rollouts (held-out grids): stream metrics only, with the level after each episode forward-filled
over the episodes a stream skipped after reaching the optimum, so every position averages all streams.
"""

from __future__ import annotations

from collections import defaultdict

from miles.utils import tracking_utils
from miles.utils.metric_utils import compute_rollout_step

from examples.codebase_adaption import codebase_metrics


def _flatten(xs):
    for x in xs or []:
        if isinstance(x, list):
            yield from _flatten(x)
        else:
            yield x


def _mean(vals):
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def _streams(samples) -> list[dict]:
    """One record per stream (dedup by episode_id and sample index), from the ACT samples."""
    out: dict = {}
    for s in samples:
        md = s.metadata or {}
        if md.get("phase") == "write" or "gridpath_stream" not in md:
            continue
        key = (md.get("episode_id"), s.index)
        rec = out.setdefault(key, {**md["gridpath_stream"], "levels": {}})
        rec["levels"][int(md.get("trial_pos", 0))] = float(md.get("level", 0.0))
    return list(out.values())


def stream_metrics(samples, prefix: str) -> dict[str, float]:
    streams = _streams(samples)
    out: dict[str, float] = {}
    if not streams:
        return out
    out[f"{prefix}/streams"] = float(len(streams))
    out[f"{prefix}/final_level"] = _mean(s["final_level"] for s in streams)
    out[f"{prefix}/reached_optimum_frac"] = _mean(1.0 if s["final_len"] >= s["oracle_len"] else 0.0 for s in streams)
    out[f"{prefix}/episodes_run"] = _mean(s["episodes_run"] for s in streams)
    by_kind = defaultdict(list)
    for s in streams:
        by_kind[s.get("kind") or "unknown"].append(s["final_level"])
    for kind, vals in by_kind.items():
        out[f"{prefix}/final_level_{kind}"] = _mean(vals)
    turns = max(int(s["turns"]) for s in streams)
    for k in range(turns):
        vals = []
        for s in streams:
            lv = s["levels"]
            if k in lv:
                vals.append(lv[k])
            elif lv and k > max(lv):  # after the stream stopped: optimum (1.0) or its last level
                vals.append(1.0 if s["final_len"] >= s["oracle_len"] else lv[max(lv)])
        if vals:
            out[f"{prefix}/level_by_episode/{k}"] = _mean(vals)
    return out


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    codebase_metrics.log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time)
    extra = stream_metrics(list(_flatten(samples)), "gridpath")
    if extra:
        extra["rollout/step"] = compute_rollout_step(args, rollout_id)
        tracking_utils.log(args, extra, step_key="rollout/step")
    return True


def log_eval_rollout_data(rollout_id, args, data, extra_metrics=None) -> bool:
    log_dict = {**(extra_metrics or {})}
    for name, rec in (data or {}).items():
        samples = list(_flatten(rec.get("samples") or []))
        log_dict[f"eval/{name}"] = _mean(s["final_level"] for s in _streams(samples))
        log_dict.update(stream_metrics(samples, f"eval/{name}/gridpath"))
    log_dict["eval/step"] = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = log_dict["eval/step"]
    tracking_utils.log(args, log_dict, step_key="eval/step")
    return True
