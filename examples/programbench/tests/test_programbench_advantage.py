"""Unit tests for programbench_advantage.py (abs_gain default vs grpo fallback)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MILES_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MILES_ROOT))

from examples.programbench import programbench_advantage as pa


def _act(
    group_index: int,
    trial_pos: int,
    reward: float,
    *,
    valid_submit: bool,
    explore: float | None = None,
    virtual_act: dict | None = None,
    uid: str = "",
):
    md = {
        "phase": "act",
        "trial_pos": trial_pos,
        "valid_submit": valid_submit,
        "compile_ok": valid_submit,
    }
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


def test_default_mode_is_abs_gain_with_explore_and_write(monkeypatch):
    monkeypatch.delenv("PB_ACT_ADV_MODE", raising=False)
    monkeypatch.delenv("PB_ACT_GAIN_SCALE", raising=False)
    monkeypatch.delenv("PB_ACT_INVALID_PENALTY", raising=False)
    monkeypatch.delenv("PB_ACT_VALID_NO_IMPROVE", raising=False)
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0.3")

    samples = [
        _act(0, 1, 0.4, valid_submit=True, explore=0.75),   # pos -> +1.2
        _act(0, 1, 0.0, valid_submit=True, explore=0.25),   # valid0 -> 0.0
        _act(0, 1, 0.0, valid_submit=False, explore=0.50),  # invalid -> -0.3
        _write(0, 2, 0.35),
        _write(0, 2, 0.10),
    ]
    raw, adv = pa.reward_post_process(_args(std_norm=True, beta=0.3), samples)
    assert raw == [0.4, 0.0, 0.0, 0.35, 0.10]

    e_mean = 0.5
    e_std = math.sqrt((0.25**2 + 0.25**2) / 3.0) + 1e-6
    e_terms = [0.3 * (e - e_mean) / e_std for e in (0.75, 0.25, 0.50)]

    assert adv[0] == pytest.approx(1.2 + e_terms[0], abs=1e-5)
    assert adv[1] == pytest.approx(0.0 + e_terms[1], abs=1e-5)
    assert adv[2] == pytest.approx(-0.3 + e_terms[2], abs=1e-5)
    # WRITE stays stock GRPO (+1, -1)
    assert adv[3] == pytest.approx(1.0, abs=1e-4)
    assert adv[4] == pytest.approx(-1.0, abs=1e-4)


def test_abs_gain_custom_overrides_no_explore(monkeypatch):
    monkeypatch.setenv("PB_ACT_ADV_MODE", "abs_gain")
    monkeypatch.setenv("PB_ACT_GAIN_SCALE", "2.0")
    monkeypatch.setenv("PB_ACT_VALID_NO_IMPROVE", "-0.05")
    monkeypatch.setenv("PB_ACT_INVALID_PENALTY", "-0.5")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0")

    samples = [
        _act(0, 0, 0.25, valid_submit=True),
        _act(0, 0, 0.0, valid_submit=True),
        _act(0, 0, 0.0, valid_submit=False),
    ]
    _, adv = pa.reward_post_process(_args(std_norm=True, beta=0.0), samples)
    assert adv == pytest.approx([0.5, -0.05, -0.5], abs=1e-6)


def test_grpo_mode_folds_virtual_stopped_streams(monkeypatch):
    monkeypatch.setenv("PB_ACT_ADV_MODE", "grpo")
    monkeypatch.delenv("CODEBASE_ACT_EXPLORE_BETA", raising=False)
    samples = [
        _act(0, 2, 0.5, valid_submit=True, virtual_act={"2": 0.0}, uid="0:2"),
        _act(0, 2, 0.0, valid_submit=True),
        _write(0, 3, 0.3),
        _write(0, 3, 0.1),
    ]
    raw, adv = pa.reward_post_process(_args(std_norm=True, beta=0.0), samples)
    assert raw == [0.5, 0.0, 0.3, 0.1]
    mean = 0.5 / 3.0
    std = math.sqrt(((0.5 - mean) ** 2 + 2 * (0.0 - mean) ** 2) / 3.0) + 1e-6
    assert adv[0] == pytest.approx((0.5 - mean) / std, abs=1e-5)
    assert adv[1] == pytest.approx((0.0 - mean) / std, abs=1e-5)
    assert adv[2] == pytest.approx(1.0, abs=1e-4)
    assert adv[3] == pytest.approx(-1.0, abs=1e-4)


def test_invalid_mode_raises(monkeypatch):
    monkeypatch.setenv("PB_ACT_ADV_MODE", "unknown_mode")
    with pytest.raises(ValueError, match="PB_ACT_ADV_MODE"):
        pa.reward_post_process(_args(), [])
