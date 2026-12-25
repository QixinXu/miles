"""Rollout and evaluation metrics for recursive RIME on ProgramBench / ProgramLab.

Training rollouts delegate standard ACT/WRITE/explore/zero-std metrics to
examples/codebase_adaption/codebase_metrics.log_rollout_data and add stream-level
ProgramBench metrics (final_level, resolved >= 1.0, near_resolved >= 0.95, compile_ok,
explicit_submit, per-episode level curves, and difficulty/language breakdowns).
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


def _mean(vals) -> float:
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def _streams(samples) -> list[dict]:
    """One record per stream (dedup by episode_id and sample index), from ACT samples."""
    out: dict = {}
    for s in samples:
        md = s.metadata or {}
        if md.get("phase") == "write" or "programbench_stream" not in md:
            continue
        key = (md.get("episode_id"), s.index)
        rec = out.setdefault(
            key,
            {
                **md["programbench_stream"],
                "levels_map": {},
                "compile_oks": [],
                "explicit_submits": [],
            },
        )
        rec["levels_map"][int(md.get("trial_pos", 0))] = float(md.get("level", 0.0))
        if md.get("compile_ok") is not None:
            rec["compile_oks"].append(1.0 if md["compile_ok"] else 0.0)
        if md.get("explicit_submit") is not None:
            rec["explicit_submits"].append(1.0 if md["explicit_submit"] else 0.0)
    return list(out.values())


def stream_metrics(samples, prefix: str) -> dict[str, float]:
    streams = _streams(samples)
    out: dict[str, float] = {}
    if not streams:
        return out
    out[f"{prefix}/streams"] = float(len(streams))
    out[f"{prefix}/final_level"] = _mean(s["final_level"] for s in streams)
    out[f"{prefix}/resolved_frac"] = _mean(1.0 if s["final_level"] >= 1.0 else 0.0 for s in streams)
    out[f"{prefix}/near_resolved_frac"] = _mean(1.0 if s["final_level"] >= 0.95 else 0.0 for s in streams)
    out[f"{prefix}/episodes_run"] = _mean(s["episodes_run"] for s in streams)

    comp = [v for s in streams for v in s["compile_oks"]]
    if comp:
        out[f"{prefix}/compile_ok_frac"] = _mean(comp)
    expl = [v for s in streams for v in s["explicit_submits"]]
    if expl:
        out[f"{prefix}/explicit_submit_frac"] = _mean(expl)

    by_diff = defaultdict(list)
    by_lang = defaultdict(list)
    for s in streams:
        if s.get("difficulty"):
            by_diff[s["difficulty"]].append(s["final_level"])
        if s.get("language"):
            by_lang[s["language"]].append(s["final_level"])
    for diff, vals in by_diff.items():
        out[f"{prefix}/final_level_diff_{diff}"] = _mean(vals)
    for lang, vals in by_lang.items():
        out[f"{prefix}/final_level_lang_{lang}"] = _mean(vals)

    turns = max(int(s["turns"]) for s in streams)
    for k in range(turns):
        vals = []
        for s in streams:
            lv = s["levels_map"]
            if k in lv:
                vals.append(lv[k])
            elif lv and k > max(lv):
                vals.append(1.0 if s["final_level"] >= 1.0 else lv[max(lv)])
        if vals:
            out[f"{prefix}/level_by_episode/{k}"] = _mean(vals)
    return out


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    codebase_metrics.log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time)
    extra = stream_metrics(list(_flatten(samples)), "programbench")
    if extra:
        extra["rollout/step"] = compute_rollout_step(args, rollout_id)
        tracking_utils.log(args, extra, step_key="rollout/step")
    return True


def log_eval_rollout_data(rollout_id, args, data, extra_metrics=None) -> bool:
    log_dict = {**(extra_metrics or {})}
    for name, rec in (data or {}).items():
        samples = list(_flatten(rec.get("samples") or []))
        log_dict[f"eval/{name}"] = _mean(s["final_level"] for s in _streams(samples))
        log_dict.update(stream_metrics(samples, f"eval/{name}/programbench"))
    log_dict["eval/step"] = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = log_dict["eval/step"]
    tracking_utils.log(args, log_dict, step_key="eval/step")
    return True
