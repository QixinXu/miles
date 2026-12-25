"""Unit tests for programbench_rollout_filter.py (abs_gain-aware zero-signal filtering)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

MILES_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MILES_ROOT))

from examples.programbench import programbench_rollout_filter as pf


def _act(group_index: int, trial_pos: int, reward: float, *, valid_submit: bool, explore: float | None = None, idx: int = 0):
    md = {
        "phase": "act",
        "trial_pos": trial_pos,
        "valid_submit": valid_submit,
        "compile_ok": valid_submit,
        "success": reward > 0.0,
        "episode_id": f"ep:{group_index}",
    }
    if explore is not None:
        md["explore_score"] = explore
    return SimpleNamespace(
        group_index=group_index,
        index=idx,
        reward=reward,
        rollout_log_probs=[0.0],
        metadata=md,
    )


def _write(group_index: int, downstream_trial_pos: int, reward: float, idx: int = 0):
    return SimpleNamespace(
        group_index=group_index,
        index=idx,
        reward=reward,
        rollout_log_probs=[0.0],
        metadata={"phase": "write", "downstream_trial_pos": downstream_trial_pos},
    )


def test_abs_gain_keeps_all_invalid_and_mixed_zero_gain_groups_and_drops_all_valid0(monkeypatch):
    monkeypatch.setenv("CODEBASE_DROP_ZERO_STD_GROUPS", "1")
    monkeypatch.setenv("PB_ACT_ADV_MODE", "abs_gain")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0")

    # Group 0 (t=0): all gain=0, both invalid -> both have adv=-0.3 -> MUST KEEP
    g0 = [_act(0, 0, 0.0, valid_submit=False, idx=0), _act(0, 0, 0.0, valid_submit=False, idx=1)]
    # Group 1 (t=0): all gain=0, mixed valid0/invalid -> MUST KEEP
    g1 = [_act(1, 0, 0.0, valid_submit=True, idx=0), _act(1, 0, 0.0, valid_submit=False, idx=1)]
    # Group 2 (t=0): all gain=0, both valid0 (adv=0.0) and beta=0 -> MUST DROP
    g2 = [_act(2, 0, 0.0, valid_submit=True, idx=0), _act(2, 0, 0.0, valid_submit=True, idx=1)]
    # Group 3 (WRITE): constant reward 0.1 -> MUST DROP
    g3 = [_write(3, 1, 0.1, idx=0), _write(3, 1, 0.1, idx=1)]
    # Group 4 (WRITE): non-constant reward -> MUST KEEP
    g4 = [_write(4, 1, 0.3, idx=0), _write(4, 1, 0.1, idx=1)]

    kept = pf.drop_zero_std_groups([g0, g1, g2, g3, g4], evaluation=False)
    flat = [s for sub in kept for s in sub]
    kept_groups = {s.group_index for s in flat}
    assert kept_groups == {0, 1, 4}


def test_abs_gain_keeps_all_valid0_when_explore_has_spread(monkeypatch):
    monkeypatch.setenv("CODEBASE_DROP_ZERO_STD_GROUPS", "1")
    monkeypatch.setenv("PB_ACT_ADV_MODE", "abs_gain")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0.3")

    g0 = [
        _act(0, 0, 0.0, valid_submit=True, explore=0.75, idx=0),
        _act(0, 0, 0.0, valid_submit=True, explore=0.25, idx=1),
    ]
    g1 = [_write(1, 1, 0.1, idx=0), _write(1, 1, 0.1, idx=1)]
    kept = pf.drop_zero_std_groups([g0, g1], evaluation=False)
    flat = [s for sub in kept for s in sub]
    assert {s.group_index for s in flat} == {0}


def test_grpo_mode_drops_all_zero_act_when_no_explore(monkeypatch):
    monkeypatch.setenv("CODEBASE_DROP_ZERO_STD_GROUPS", "1")
    monkeypatch.setenv("PB_ACT_ADV_MODE", "grpo")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0")

    g0 = [_act(0, 0, 0.0, valid_submit=False, idx=0), _act(0, 0, 0.0, valid_submit=False, idx=1)]
    g1 = [_act(1, 0, 0.4, valid_submit=True, idx=0), _act(1, 0, 0.0, valid_submit=True, idx=1)]
    kept = pf.drop_zero_std_groups([g0, g1], evaluation=False)
    flat = [s for sub in kept for s in sub]
    assert {s.group_index for s in flat} == {1}
