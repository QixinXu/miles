"""Unit tests for ProgramBench Protocol B rollout, action parsing, prompts, and guards."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MILES_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MILES_ROOT))

from miles.utils.types import Sample

from examples.programbench import pb_env as PBE
from examples.programbench import programbench_judge as PBJ
from examples.programbench import programbench_metrics as PBM
from examples.programbench import programbench_rollout as PBR
from examples.programbench import prompts as PBP


class _FakeTokenizer:
    """Deterministic byte-level tokenizer for unit tests (no model download needed)."""

    IM_END = 256

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.IM_END if token == "<|im_end|>" else 257

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True, tools=None):
        chunks = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            chunks.append("<assistant><think>\n" if enable_thinking else "<assistant>")
        return "".join(chunks)

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [b for b in text.encode("utf-8")]}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = bytes(i for i in ids if 0 <= i < 256)
        return raw.decode("utf-8", errors="replace")


class _ScriptedBackend:
    """Fake _MilesBackend returning scripted ACT/WRITE responses."""

    def __init__(self, tok: _FakeTokenizer, responses: list[str]):
        self.tok = tok
        self.im_end = tok.IM_END
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.last_ids: list[int] = []
        self.prompts_seen: list[str] = []

    def reset(self) -> None:
        self.calls, self.last_ids = [], []

    def encode_chat(self, messages, tools, thinking) -> list[int]:
        text = self.tok.apply_chat_template(messages, tools=tools, enable_thinking=thinking)
        self.prompts_seen.append(text)
        return self.encode(text)

    def encode(self, text: str) -> list[int]:
        return self.tok(text)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    async def generate(self, ids: list[int], max_new: int):
        text = self._responses.pop(0)
        resp_ids = self.encode(text) + [self.im_end]
        lps = [-0.1] * len(resp_ids)
        self.calls.append({"start": len(ids), "resp": resp_ids, "lps": lps, "finish": "stop"})
        self.last_ids = list(ids)
        return text, resp_ids, lps, "stop"


class _FakeWorkspace:
    """Fake container recording restore/exec/pack/cleanup calls."""

    instances: list["_FakeWorkspace"] = []

    def __init__(self, task: PBE.TaskSpec, cfg):
        self.task = task
        self.restored_from: list[str] = []
        self.commands: list[str] = []
        self.cleaned = False
        self.payload = b"clean"
        _FakeWorkspace.instances.append(self)

    def restore_workspace(self, tar_path: Path) -> None:
        self.payload = Path(tar_path).read_bytes()
        self.restored_from.append(self.payload.decode("utf-8", errors="replace"))

    def exec_bash(self, command: str, *, timeout: int = 180):
        self.commands.append(command)
        self.payload = f"cmd:{command}".encode("utf-8")
        return {"output": f"ran: {command}", "returncode": 0, "exception_info": ""}

    def pack_submission(self, dest_tar: Path) -> Path:
        Path(dest_tar).write_bytes(self.payload)
        return Path(dest_tar)

    def cleanup(self) -> None:
        self.cleaned = True


def test_parse_bash_action_tool_call_and_fenced():
    a = PBE.parse_bash_action('<tool_call>{"name": "bash", "arguments": {"command": "ls -la"}}</tool_call>')
    assert a.error is None and a.command == "ls -la" and not a.is_submit

    # Qwen3.5 / Qwen3.8 native XML tool_call format
    ax = PBE.parse_bash_action(
        "<tool_call>\n<function=bash>\n<parameter=command>\nls -la /workspace\n</parameter>\n</function>\n</tool_call>"
    )
    assert ax.error is None and ax.command == "ls -la /workspace" and not ax.is_submit

    ax_sub = PBE.parse_bash_action(
        "<tool_call>\n<function=bash>\n<parameter=command>\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n</parameter>\n</function>\n</tool_call>"
    )
    assert ax_sub.error is None and ax_sub.is_submit

    ax_bad = PBE.parse_bash_action(
        "<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>"
    )
    assert ax_bad.error is not None and "Unknown tool" in ax_bad.error

    b = PBE.parse_bash_action('Let me submit.\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```')
    assert b.error is None and b.is_submit

    c = PBE.parse_bash_action("```bash\nls\n```\n```bash\npwd\n```")
    assert c.error is not None and "2" in c.error

    d = PBE.parse_bash_action("no command here")
    assert d.error is not None


def test_prompts_configured_and_message_building():
    assert PBP.write_prompts_configured()
    assert PBJ.judge_prompt_configured()

    msgs = PBP.build_write_messages(
        "### Specification & Behavior\n- a\n- b\n\n### Attempts & Lessons\n- c\n- d",
        "[user]\nrun tests",
        eval_summary="Previous attempt (turn 1): compile OK, 40/100 (40.0%).",
    )
    assert len(msgs) == 3
    assert msgs[0]["role"] == "system" and "MEMORY" in msgs[0]["content"]
    assert "[Evaluation outcome]" in msgs[1]["content"]
    assert "### Specification & Behavior" in msgs[2]["content"]
    assert "### Attempts & Lessons" in msgs[2]["content"]


def test_memory_format_ok_default_sections():
    good = (
        "### Specification & Behavior\n"
        "- flag -v prints version string to stdout\n"
        "- invalid flag exits with code 2 and writes usage to stderr\n\n"
        "### Attempts & Lessons\n"
        "- turn 1 compiled and passed 40/100 hidden tests (kept as best)\n"
        "- next lead: probe stdin piping and --json formatting against ./executable"
    )
    assert PBP.memory_format_ok(good, prev_memory="")
    assert not PBP.memory_format_ok(good, prev_memory=good)
    assert not PBP.memory_format_ok("### Specification & Behavior\n- only one\n\n### Attempts & Lessons\n- a\n- b")
    assert not PBP.memory_format_ok(good + "\n\n### Extra Section\n- x\n- y")
    assert not PBP.memory_format_ok(good + "\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    assert not PBP.memory_format_ok(good + "\nAbove is the entire transcript")


def test_protocol_b_rollout_carry_revert_and_early_stop(monkeypatch, tmp_path):
    """End-to-end mocked 4-turn stream testing:
      - Turn 0: compiles, 40/100 (0.40) -> new best (gain 0.40), workspace carried to turn 1.
      - Turn 1: compiles, 30/100 (0.30) -> regressed, reverted to turn 0 workspace (gain 0.0, valid_submit=True).
      - Turn 2: compile fail -> reverted to turn 0 workspace (gain 0.0, valid_submit=False).
      - Turn 3: compiles, 100/100 (1.00) -> solved! gain 0.60, WRITE trained for turns 0..2, omitted on turn 3.
    """
    _FakeWorkspace.instances.clear()
    monkeypatch.setenv("PB_TURNS", "4")
    monkeypatch.setenv("PB_BUDGET", "32768")
    monkeypatch.setenv("PB_WRITE_WINDOW", "2")
    monkeypatch.setenv("PB_WRITE_FORMAT_BONUS", "0.1")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0.3")
    monkeypatch.setenv("PB_TRAJ_DIR", str(tmp_path / "traj"))

    def _mem(tag: str) -> str:
        return (
            f"think</think>### Specification & Behavior\n"
            f"- observed fact {tag}a\n"
            f"- observed fact {tag}b\n\n"
            f"### Attempts & Lessons\n"
            f"- attempt {tag} outcome and diagnosis\n"
            f"- lead {tag}: probe edge flags against ./executable"
        )

    tok = _FakeTokenizer()
    scripted = [
        # Turn 0 ACT (edit + submit) then WRITE
        "plan</think>```bash\necho v1\n```",
        "done</think>```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
        _mem("t0"),
        # Turn 1 ACT (edit + submit) then WRITE
        "plan</think>```bash\necho v2_bad\n```",
        "done</think>```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
        _mem("t1"),
        # Turn 2 ACT (edit + submit) then WRITE
        "plan</think>```bash\necho v3_broken\n```",
        "done</think>```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
        _mem("t2"),
        # Turn 3 ACT (edit + submit) then WRITE
        "plan</think>```bash\necho v4_perfect\n```",
        "done</think>```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
        _mem("t3"),
    ]
    backend = _ScriptedBackend(tok, scripted)

    outcomes = [
        PBE.EvalOutcome(compile_ok=True, passed=40, total=100, score=0.40),
        PBE.EvalOutcome(compile_ok=True, passed=30, total=100, score=0.30),
        PBE.EvalOutcome(compile_ok=False, passed=0, total=100, score=0.0, error_code="compile_failed"),
        PBE.EvalOutcome(compile_ok=True, passed=100, total=100, score=1.00),
    ]
    eval_idx = {"i": 0}

    def fake_eval(task, tar_path, explicit):
        out = outcomes[eval_idx["i"]]
        eval_idx["i"] += 1
        return out

    async def fake_judge(prev: str, cur: str):
        return {
            "new_discoveries": 2,
            "error_correction": 1,
            "verification_targets": 1,
            "non_redundant_change": 2,
            "explore_score": 0.75,
            "brief_reason": "ok",
        }

    seed = Sample(
        group_index=0,
        index=0,
        prompt="org__demo.1234",
        metadata={
            "split": "train",
            "turns": 4,
            "task": {
                "instance_id": "org__demo.1234",
                "dataset": "programlab",
                "difficulty": "easy",
                "language": "go",
                "active_tests": 100,
            },
        },
    )
    args = SimpleNamespace(seq_length=32768, use_tis=False, get_mismatch_metrics=False, codebase_act_explore_beta=0.3)
    state = SimpleNamespace(tokenizer=tok)

    out = asyncio.run(
        PBR.run_stream(
            args=args,
            state=state,
            seed=seed,
            sampling_params={"temperature": 1.0},
            evaluation=False,
            backend_factory=lambda _tok, _sp: backend,
            workspace_factory=lambda task, cfg: _FakeWorkspace(task, cfg),
            evaluator_fn=fake_eval,
            judge_fn=fake_judge,
        )
    )

    # All 4 workspaces cleaned up; turns 1, 2, 3 all restored turn 0's winning snapshot ("cmd:echo v1").
    assert len(_FakeWorkspace.instances) == 4
    assert all(w.cleaned for w in _FakeWorkspace.instances)
    assert _FakeWorkspace.instances[0].restored_from == []
    assert _FakeWorkspace.instances[1].restored_from == ["cmd:echo v1"]
    assert _FakeWorkspace.instances[2].restored_from == ["cmd:echo v1"]
    assert _FakeWorkspace.instances[3].restored_from == ["cmd:echo v1"]

    acts = [s for s in out.samples if s.metadata["phase"] == "act"]
    writes = [s for s in out.samples if s.metadata["phase"] == "write"]
    assert len(acts) == 4
    assert len(writes) == 3  # turn 3 has no downstream episode

    assert [round(s.reward, 4) for s in acts] == [0.4, 0.0, 0.0, 0.6]
    assert [s.metadata["valid_submit"] for s in acts] == [True, True, False, True]
    assert all(s.metadata["explore_score"] == 0.75 for s in acts)

    # WRITE gated_windowed (K=2, bonus=0.1) over level_seq = [0.4, 0.4, 0.4, 1.0]:
    # k=0: mean([0.4, 0.4]) - mean([0.4]) + 0.1 = 0.1
    # k=1: mean([0.4, 1.0]) - mean([0.4, 0.4]) + 0.1 = 0.4
    # k=2: mean([1.0]) - mean([0.4, 0.4]) + 0.1 = 0.7
    assert [round(s.reward, 4) for s in writes] == [0.1, 0.4, 0.7]

    # Metrics helper aggregates cleanly.
    metrics = PBM.stream_metrics(out.samples, "programbench")
    assert metrics["programbench/final_level"] == pytest.approx(1.0)
    assert metrics["programbench/resolved_frac"] == pytest.approx(1.0)
    assert metrics["programbench/compile_ok_frac"] == pytest.approx(0.75)

    # Trajectory JSON was persisted.
    traj_files = list((tmp_path / "traj").rglob("*.json"))
    assert len(traj_files) == 1
    rec = json.loads(traj_files[0].read_text())
    assert rec["stream"]["final_level"] == 1.0


def test_protocol_b_early_stop_pads_level_seq_and_virtual_act(monkeypatch, tmp_path):
    """Stream hitting 100% on turn 0 stops early, pads level_seq with 1.0, and sets virtual_act."""
    _FakeWorkspace.instances.clear()
    monkeypatch.setenv("PB_TURNS", "4")
    monkeypatch.setenv("PB_BUDGET", "32768")
    monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", "0")
    monkeypatch.delenv("PB_TRAJ_DIR", raising=False)

    tok = _FakeTokenizer()
    backend = _ScriptedBackend(
        tok,
        [
            "done</think>```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
            (
                "think</think>### Specification & Behavior\n- a\n- b\n\n"
                "### Attempts & Lessons\n- c\n- d"
            ),
        ],
    )
    seed = Sample(
        group_index=1,
        index=2,
        prompt="org__fast.9999",
        metadata={
            "split": "train",
            "turns": 4,
            "task": {"instance_id": "org__fast.9999", "dataset": "programlab", "active_tests": 50},
        },
    )
    args = SimpleNamespace(seq_length=32768, use_tis=False, get_mismatch_metrics=False, codebase_act_explore_beta=0.0)
    state = SimpleNamespace(tokenizer=tok)

    out = asyncio.run(
        PBR.run_stream(
            args=args,
            state=state,
            seed=seed,
            sampling_params={"temperature": 1.0},
            evaluation=False,
            backend_factory=lambda _tok, _sp: backend,
            workspace_factory=lambda task, cfg: _FakeWorkspace(task, cfg),
            evaluator_fn=lambda task, tar_path, explicit: PBE.EvalOutcome(
                compile_ok=True, passed=50, total=50, score=1.0
            ),
        )
    )

    assert len(_FakeWorkspace.instances) == 1
    acts = [s for s in out.samples if s.metadata["phase"] == "act"]
    writes = [s for s in out.samples if s.metadata["phase"] == "write"]
    assert len(acts) == 1
    assert len(writes) == 0
    assert acts[0].metadata["programbench_stream"]["levels"] == [1.0, 1.0, 1.0, 1.0]
    assert acts[0].metadata["virtual_act"] == {"1": 0.0, "2": 0.0, "3": 0.0}


def test_make_train_data_filters_and_decontaminates(tmp_path):
    from examples.programbench import make_train_data as mtd

    inst_file = tmp_path / "instances.jsonl"
    rows = [
        {"instance_id": "org__a.111", "repo": "org/a", "difficulty": "easy", "language": "go", "loc": 1000, "active_tests": 80},
        {"instance_id": "org__b.222", "repo": "org/b", "difficulty": "medium", "language": "rs", "loc": 8000, "active_tests": 120},
        {"instance_id": "org__c.333", "repo": "org/c", "difficulty": "easy", "language": "rs", "loc": 1200, "active_tests": 90},
    ]
    inst_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    excl_file = tmp_path / "exclude.txt"
    excl_file.write_text("org__c.999\n")  # same repo org/c, different commit -> must still exclude!
    out_file = tmp_path / "out.jsonl"

    old_argv = sys.argv
    try:
        sys.argv = [
            "make_train_data.py",
            "--instances", str(inst_file),
            "--difficulty", "easy",
            "--exclude-ids", str(excl_file),
            "--turns", "6",
            "--out", str(out_file),
        ]
        mtd.main()
    finally:
        sys.argv = old_argv

    emitted = [json.loads(ln) for ln in out_file.read_text().splitlines() if ln.strip()]
    assert [r["prompt"] for r in emitted] == ["org__a.111"]
    assert emitted[0]["metadata"]["turns"] == 6
    assert emitted[0]["metadata"]["task"]["docker_org"] == "ghcr.io/programlab-agent"
    spec_lab = PBE.TaskSpec.from_dict(emitted[0]["metadata"]["task"])
    assert spec_lab.evaluator_image_and_tag == ("ghcr.io/programlab-agent/programlab", "org__a.111")
    spec_pb = PBE.TaskSpec.from_dict({"instance_id": "org__a.111", "dataset": "programbench"})
    assert spec_pb.evaluator_image_and_tag == ("programbench/org_1776_a.111", "task_cleanroom_v6")


def test_act_only_modes_with_and_without_explore(monkeypatch):
    """PB_TRAIN_ACT_ONLY=1 keeps WRITE running in rollout (memory carry + optional explore judge)
    while excluding all WRITE samples from the returned training batch.
    """
    def _run(beta: float):
        _FakeWorkspace.instances.clear()
        monkeypatch.setenv("PB_TURNS", "2")
        monkeypatch.setenv("PB_BUDGET", "32768")
        monkeypatch.setenv("PB_TRAIN_ACT_ONLY", "1")
        monkeypatch.setenv("CODEBASE_ACT_EXPLORE_BETA", str(beta))
        monkeypatch.delenv("PB_TRAJ_DIR", raising=False)

        tok = _FakeTokenizer()
        mem0 = (
            "think</think>### Specification & Behavior\n- f1\n- f2\n\n"
            "### Attempts & Lessons\n- l1\n- l2"
        )
        mem1 = (
            "think</think>### Specification & Behavior\n- f1\n- f3\n\n"
            "### Attempts & Lessons\n- l1\n- l3"
        )
        backend = _ScriptedBackend(
            tok,
            [
                "done</think>```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
                mem0,
                "done</think>```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
                mem1,
            ],
        )
        scores = [0.25, 0.50]
        idx = {"i": 0}

        def fake_eval(task, tar_path, explicit):
            s = scores[idx["i"]]
            idx["i"] += 1
            return PBE.EvalOutcome(compile_ok=True, passed=int(s * 100), total=100, score=s)

        judge_calls: list[tuple[str, str]] = []

        async def fake_judge(prev: str, cur: str):
            judge_calls.append((prev, cur))
            return {
                "new_discoveries": 2,
                "error_correction": 1,
                "verification_targets": 2,
                "non_redundant_change": 1,
                "explore_score": 0.75,
                "brief_reason": "good",
            }

        seed = Sample(
            group_index=0,
            index=0,
            prompt="org__demo.1234",
            metadata={
                "split": "train",
                "turns": 2,
                "task": {"instance_id": "org__demo.1234", "dataset": "programlab", "active_tests": 100},
            },
        )
        args = SimpleNamespace(
            seq_length=32768, use_tis=False, get_mismatch_metrics=False, codebase_act_explore_beta=beta
        )
        state = SimpleNamespace(tokenizer=tok)
        out = asyncio.run(
            PBR.run_stream(
                args=args,
                state=state,
                seed=seed,
                sampling_params={"temperature": 1.0},
                evaluation=False,
                backend_factory=lambda _tok, _sp: backend,
                workspace_factory=lambda task, cfg: _FakeWorkspace(task, cfg),
                evaluator_fn=fake_eval,
                judge_fn=fake_judge,
            )
        )
        return out.samples, backend.prompts_seen, judge_calls

    # 1. ACT-only without exploration reward: no WRITE samples, judge never called, memory still injected on turn 1.
    samples0, prompts0, jcalls0 = _run(beta=0.0)
    assert [s.metadata["phase"] for s in samples0] == ["act", "act"]
    assert jcalls0 == []
    assert all("explore_score" not in s.metadata for s in samples0)
    assert "[Memory of what you've learned so far]" in prompts0[2]  # turn 1 ACT prompt has turn 0 memory

    # 2. ACT-only + exploration reward: no WRITE samples, judge called on both memory deltas, ACT tagged.
    samples1, prompts1, jcalls1 = _run(beta=0.3)
    assert [s.metadata["phase"] for s in samples1] == ["act", "act"]
    assert len(jcalls1) == 2
    assert all(s.metadata["explore_score"] == 0.75 for s in samples1)
    assert "[Memory of what you've learned so far]" in prompts1[2]


def test_pbdocker_isolated_home_and_no_pip_no_index():
    pbd = (MILES_ROOT / "examples/programbench/pbdocker").read_text()
    assert "PIP_NO_INDEX" not in pbd
    assert '"--home"' in pbd and ":/pb_home" in pbd
    assert '("PYTHONUSERBASE", "/pb_home/.local")' in pbd
    assert '("PIP_CACHE_DIR", "/pb_home/.cache/pip")' in pbd
    assert '("HOME", "/pb_home")' not in pbd


