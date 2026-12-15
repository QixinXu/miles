"""Unit tests for gridpath_advantage.py (stock GRPO vs opt-in abs_gain mode)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MILES_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MILES_ROOT))

from examples.gridpath import gridpath_advantage as ga


def _act(group_index: int, trial_pos: int, reward: float, *, best_len: int | None, explore: float | None = None, virtual_act: dict | None = None, uid: str = ""):
    md = {"phase": "act", "trial_pos": trial_pos, "best_len": best_len}
    if explore is not None:
        md["explore_score"] = explore
    if virtual_act is not None:
        md["virtual_act"] = virtual_act
        md["stream_uid"] = uid
    return SimpleNamespace(group_index=group_index, reward=reward, metadata=md)


def _write(group_index: int, downstream_trial_pos: int, reward: float):
    return SimpleNamespace(
        group_index=group_index,
        reward=reward,
        metadata={"phase": "write", "downstream_trial_pos": downstream_trial_pos},
    )


def _args(std_norm: bool = True, beta: float = 0.0):
    return SimpleNamespace(grpo_std_normalization=std_norm, codebase_act_explore_beta=beta)


def test_default_mode_is_stock_grpo_with_virtual(monkeypatch):
    monkeypatch.delenv("GRIDPATH_ACT_ADV_MODE", raising=False)
    monkeypatch.delenv("CODEBASE_ACT_EXPLORE_BETA", raising=False)
    samples = [
        _act(0, 2, 0.5, best_len=14, virtual_act={"2": 0.0}, uid="0:2"),
        _act(0, 2, 0.0, best_len=12),
        _write(0, 3, 0.3),
        _write(0, 3, 0.1),
    ]
    raw, adv = ga.reward_post_process(_args(std_norm=True, beta=0.0), samples)
    assert raw == [0.5, 0.0, 0.3, 0.1]
    # ACT values with virtual 0.0 -> [0.5, 0.0, 0.0], mean=1/6, std=sqrt(((2/6)^2 + 2*(1/6)^2)/3) = sqrt(2)/6
    mean = 0.5 / 3.0
    std = math.sqrt(((0.5 - mean) ** 2 + 2 * (0.0 - mean) ** 2) / 3.0) + 1e-6
    assert adv[0] == pytest.approx((0.5 - mean) / std, abs=1e-5)
    assert adv[1] == pytest.approx((0.0 - mean) / std, abs=1e-5)
    # WRITE untouched standard GRPO: +1, -1
    assert adv[2] == pytest.approx(1.0, abs=1e-4)
    assert adv[3] == pytest.approx(-1.0, abs=1e-4)


def test_abs_gain_mode_values_and_explore_and_write(monkeypatch):
    monkeypatch.setenv("GRIDPATH_ACT_ADV_MODE", "abs_gain")
    monkeypatch.setenv("GRIDPATH_ACT_GAIN_SCALE", "3.0")
    monkeypatch.setenv("GRIDPATH_ACT_INVALID_PENALTY", "-0.3")
    monkeypatch.setenv("GRIDPATH_ACT_VALID_NO_IMPROVE", "0.0")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0.3")

    samples = [
        _act(0, 2, 0.5, best_len=14, explore=0.75, virtual_act={"2": 0.0}, uid="0:9"),  # gain>0 -> +1.5
        _act(0, 2, 0.0, best_len=12, explore=0.25),                                      # valid no improve -> 0.0
        _act(0, 2, 0.0, best_len=None, explore=0.50),                                    # invalid/0-submit -> -0.3
        _write(0, 3, 0.4),
        _write(0, 3, 0.1),
    ]
    raw, adv = ga.reward_post_process(_args(std_norm=True, beta=0.3), samples)
    assert raw == [0.5, 0.0, 0.0, 0.4, 0.1]

    # Explore scores [0.75, 0.25, 0.50] -> mean 0.50, std = sqrt((0.25^2 + 0.25^2)/3)
    e_mean = 0.5
    e_std = math.sqrt((0.25**2 + 0.25**2 + 0.0) / 3.0) + 1e-6
    e_terms = [0.3 * (e - e_mean) / e_std for e in (0.75, 0.25, 0.50)]

    assert adv[0] == pytest.approx(1.5 + e_terms[0], abs=1e-5)
    assert adv[1] == pytest.approx(0.0 + e_terms[1], abs=1e-5)
    assert adv[2] == pytest.approx(-0.3 + e_terms[2], abs=1e-5)
    # WRITE stays standard GRPO (+1, -1)
    assert adv[3] == pytest.approx(1.0, abs=1e-4)
    assert adv[4] == pytest.approx(-1.0, abs=1e-4)


def test_abs_gain_custom_overrides_no_explore(monkeypatch):
    monkeypatch.setenv("GRIDPATH_ACT_ADV_MODE", "abs_gain")
    monkeypatch.setenv("GRIDPATH_ACT_GAIN_SCALE", "2.0")
    monkeypatch.setenv("GRIDPATH_ACT_INVALID_PENALTY", "-0.5")
    monkeypatch.setenv("GRIDPATH_ACT_VALID_NO_IMPROVE", "-0.1")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0")

    samples = [
        _act(0, 0, 0.25, best_len=12),
        _act(0, 0, 0.0, best_len=10),
        _act(0, 0, 0.0, best_len=None),
    ]
    _, adv = ga.reward_post_process(_args(std_norm=True, beta=0.0), samples)
    assert adv == pytest.approx([0.5, -0.1, -0.5], abs=1e-6)


def test_invalid_mode_raises(monkeypatch):
    monkeypatch.setenv("GRIDPATH_ACT_ADV_MODE", "typo_mode")
    with pytest.raises(ValueError, match="GRIDPATH_ACT_ADV_MODE"):
        ga.reward_post_process(_args(), [])
