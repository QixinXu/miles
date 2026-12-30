"""ProgramBench / ProgramLab cleanroom container runtime, action parser, and evaluator bridge.

Designed to work transparently with both standard Docker and orchard's rootless enroot shim
(set PROGRAMBENCH_DOCKER_EXECUTABLE=pbdocker).

Key invariants:
  - Cleanroom workspace isolation: containers run offline (`--network none`) in `/workspace`.
  - Safe workspace carry (Protocol B): restoring a previous best `submission.tar.gz` into a
    fresh cleanroom container NEVER overwrites the reference `./executable` (which is stashed
    or excluded during unpack).
  - Submission packing excludes `./executable` so the evaluator always verifies a fresh build
    from `./compile.sh` (matching ProgramBench's official `_compile_executable` contract).
  - Evaluation delegates directly to `programbench.eval.eval.Evaluator`, supporting both
    ProgramLab (`ghcr.io/programlab-agent` + `Program-Lab/ProgramLab-Tests`) and upstream
    ProgramBench (`programbench` + `programbench/ProgramBench-Tests`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

BASH_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside /workspace and return its output and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_XML_FUNC_RE = re.compile(r"<function=([^\s>]+)>\s*(.*?)\s*</function>", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([^\s>]+)>(.*?)</parameter>", re.S)
_FENCED_BASH_RE = re.compile(r"```(?:bash|sh)\s*\n(.*?)```", re.S)
_SUBMIT_CMD_RE = re.compile(r"^\s*echo\s+['\"]?COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT['\"]?\s*$")

# Serialize process-global env updates when routing Evaluator between ProgramLab and ProgramBench.
_EVAL_ENV_LOCK = threading.Lock()


@dataclass
class TaskSpec:
    """Metadata describing one ProgramLab or ProgramBench task."""

    instance_id: str
    image: str = ""
    dataset: str = "programlab"  # "programlab" or "programbench"
    docker_org: str = ""
    hf_repo: str = ""
    image_tag: str = "task_cleanroom_v6"
    difficulty: str = ""
    language: str = ""
    loc: int = 0
    active_tests: int = 0
    repo: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskSpec":
        dataset = str(d.get("dataset") or "programlab").strip().lower()
        default_org = "ghcr.io/programlab-agent" if dataset == "programlab" else "programbench"
        default_hf = "Program-Lab/ProgramLab-Tests" if dataset == "programlab" else "programbench/ProgramBench-Tests"
        iid = str(d["instance_id"])
        docker_org = str(d.get("docker_org") or default_org)
        image = str(d.get("image") or "")
        if not image:
            tag = str(d.get("image_tag") or "task_cleanroom_v6")
            if dataset == "programlab":
                image = f"{docker_org}/programlab:{iid}"
            else:
                image = f"{docker_org}/{iid.replace('__', '_1776_')}:{tag}"
        return cls(
            instance_id=iid,
            image=image,
            dataset=dataset,
            docker_org=docker_org,
            hf_repo=str(d.get("hf_repo") or default_hf),
            image_tag=str(d.get("image_tag") or "task_cleanroom_v6"),
            difficulty=str(d.get("difficulty") or ""),
            language=str(d.get("language") or ""),
            loc=int(d.get("loc") or 0),
            active_tests=int(d.get("active_tests") or 0),
            repo=str(d.get("repo") or ""),
        )

    @property
    def evaluator_image_and_tag(self) -> tuple[str, str]:
        """Return (image_name, image_tag) passed to programbench.eval.eval.Evaluator.

        Uses ``self.image`` directly (e.g. ``ghcr.io/programlab-agent/programlab:<id>`` for
        ProgramLab, ``programbench/<id_1776>:task_cleanroom_v6`` for ProgramBench) so both
        pre-tagged images and direct GHCR pulls work without manual ``docker tag``.
        """
        if ":" in self.image:
            name, tag = self.image.rsplit(":", 1)
            return name, tag
        return f"{self.docker_org}/{self.instance_id.replace('__', '_1776_')}", self.image_tag

    @property
    def evaluator_image_name(self) -> str:
        return self.evaluator_image_and_tag[0]


@dataclass
class EvalOutcome:
    """Result of scoring one submission.tar.gz against hidden behavioral tests."""

    compile_ok: bool
    passed: int
    total: int
    score: float
    error_code: str | None = None
    error_details: str | None = None
    wall_seconds: float = 0.0
    explicit_submit: bool = True

    @property
    def valid_submit(self) -> bool:
        """True iff the attempt produced a compiled executable that entered behavioral testing."""
        return bool(self.compile_ok)


@dataclass
class ParsedAction:
    """Result of parsing a single ACT assistant message."""

    command: str | None = None
    is_submit: bool = False
    error: str | None = None
    tool_name: str = "bash"


def parse_bash_action(text: str) -> ParsedAction:
    """Extract a bash command from Qwen3.5 <tool_call> tags or a single ```bash block.

    Supports both native tool-calling (mini-swe-agent / Qwen3.5) and fenced bash blocks
    (codebase_adaption style). Rejects ambiguous multi-block responses so the model learns
    clean single-action turns.
    """
    raw = (text or "").strip()
    if not raw:
        return ParsedAction(error="Empty response; emit a bash tool call or one ```bash block.")

    tool_matches = _TOOL_CALL_RE.findall(raw)
    if tool_matches:
        if len(tool_matches) > 1:
            return ParsedAction(
                error=f"Found {len(tool_matches)} tool calls; emit exactly one bash tool call per turn."
            )
        body = tool_matches[0].strip()
        # Support both Qwen3.5/3.8 native XML tool_call (<function=bash><parameter=command>...)
        # and standard JSON tool_call ({"name": "bash", "arguments": {"command": ...}}).
        xml_m = _XML_FUNC_RE.search(body)
        if xml_m is not None:
            name = xml_m.group(1).strip()
            if name != "bash":
                return ParsedAction(error=f"Unknown tool {name!r}; only 'bash' is available.")
            params = {m.group(1).strip(): m.group(2) for m in _XML_PARAM_RE.finditer(xml_m.group(2))}
            if "command" not in params:
                return ParsedAction(error="bash tool call requires string argument 'command'.")
            cmd = params["command"].strip()
            if not cmd:
                return ParsedAction(error="bash command must be non-empty.")
            return ParsedAction(command=cmd, is_submit=bool(_SUBMIT_CMD_RE.match(cmd)))
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as exc:
            return ParsedAction(error=f"Malformed tool_call JSON: {exc}")
        name = str(obj.get("name") or "")
        if name != "bash":
            return ParsedAction(error=f"Unknown tool {name!r}; only 'bash' is available.")
        args = obj.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                return ParsedAction(error=f"Malformed tool_call arguments JSON: {exc}")
        if not isinstance(args, dict) or not isinstance(args.get("command"), str):
            return ParsedAction(error="bash tool call requires string argument 'command'.")
        cmd = args["command"].strip()
        if not cmd:
            return ParsedAction(error="bash command must be non-empty.")
        return ParsedAction(command=cmd, is_submit=bool(_SUBMIT_CMD_RE.match(cmd)))

    bash_blocks = _FENCED_BASH_RE.findall(raw)
    if len(bash_blocks) > 1:
        return ParsedAction(
            error=(
                f"Your previous response contained {len(bash_blocks)} ```bash code blocks; "
                "exactly ONE is required, so no command was executed."
            )
        )
    if len(bash_blocks) == 1:
        cmd = bash_blocks[0].strip()
        if not cmd:
            return ParsedAction(error="Empty ```bash block; provide a non-empty command.")
        return ParsedAction(command=cmd, is_submit=bool(_SUBMIT_CMD_RE.match(cmd)))

    return ParsedAction(error="No bash tool call or ```bash code block found in your response.")


def format_observation(
    *,
    output: str,
    returncode: int,
    exception_info: str = "",
    max_chars: int = 10000,
    steps_remaining: int | None = None,
) -> str:
    """Format command output mirroring mini-swe-agent's programbench.yaml observation_template."""
    parts: list[str] = []
    if exception_info:
        parts.append(f"<exception>{exception_info}</exception>")
    parts.append(f"<returncode>{returncode}</returncode>")
    text = output or ""
    if len(text) < max_chars:
        parts.append(f"<output>\n{text}\n</output>")
    else:
        half = max_chars // 2
        elided = len(text) - max_chars
        parts.append(
            "<warning>\n"
            "The output of your last command was too long.\n"
            "Please try a different command that produces less output (e.g., head, tail, sed, or redirect to a file).\n"
            "</warning>\n"
            f"<output_head>\n{text[:half]}\n</output_head>\n"
            f"<elided_chars>\n{elided} characters elided\n</elided_chars>\n"
            f"<output_tail>\n{text[-half:]}\n</output_tail>"
        )
    if steps_remaining is not None and steps_remaining <= 10:
        parts.append(
            f"<IMPORTANT>\nYou have {steps_remaining} command steps remaining in this attempt. "
            "Ensure `./compile.sh` builds `./executable` cleanly, then submit with "
            "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.\n</IMPORTANT>"
        )
    return "\n".join(parts)


class ProgramBenchWorkspace:
    """Manage one offline cleanroom container for an ACT episode."""

    def __init__(
        self,
        *,
        image: str,
        executable: str | None = None,
        cpus: int = 8,
        cmd_timeout: int = 180,
        container_timeout: str = "2h",
        memory_limit: str = "",
        user: str = "",
        extra_run_args: list[str] | None = None,
    ):
        self.image = image
        self.executable = executable or os.environ.get("PROGRAMBENCH_DOCKER_EXECUTABLE", "docker")
        self.cpus = int(cpus)
        self.cmd_timeout = int(cmd_timeout)
        self._name = f"pb-rime-{uuid.uuid4().hex[:12]}"
        self.container_id: str | None = None

        run_args = [
            "--rm",
            "--network",
            "none",
            "--cpus",
            str(self.cpus),
            "-w",
            "/workspace",
            "-e",
            "PAGER=cat",
            "-e",
            "MANPAGER=cat",
            "-e",
            "LESS=-R",
            "-e",
            "PIP_PROGRESS_BAR=off",
            "-e",
            "TQDM_DISABLE=1",
        ]
        if memory_limit:
            run_args.extend(["--memory", memory_limit, "--memory-swap", memory_limit])
        if user:
            run_args.extend(["--user", user])
        if extra_run_args:
            run_args.extend(extra_run_args)

        cmd = [self.executable, "run", "-d", "--init", "--name", self._name, *run_args, self.image, "sleep", container_timeout]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to start workspace container ({self.image}): {res.stderr.strip()}")
        self.container_id = res.stdout.strip() or self._name

    def exec_bash(self, command: str, *, timeout: int | None = None) -> dict[str, Any]:
        """Run one bash command in `/workspace` with timeout and orphan cleanup."""
        assert self.container_id is not None
        t_lim = int(timeout or self.cmd_timeout)
        cmd = [self.executable, "exec", "-w", "/workspace", self.container_id, "bash", "-lc", command]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=t_lim)
            return {
                "output": (res.stdout or "") + (res.stderr or ""),
                "returncode": int(res.returncode),
                "exception_info": "",
            }
        except subprocess.TimeoutExpired as exc:
            # Sweep lingering subprocesses inside the container (same pattern as programbench.container).
            try:
                subprocess.run(
                    [
                        self.executable,
                        "exec",
                        self.container_id,
                        "bash",
                        "-c",
                        "kill -KILL -1 2>/dev/null; sleep 0.2; kill -KILL -1 2>/dev/null; true",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except Exception:
                pass
            partial = ""
            if exc.stdout:
                partial += exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
            if exc.stderr:
                partial += exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
            return {
                "output": partial,
                "returncode": -1,
                "exception_info": f"Command timed out after {t_lim}s",
            }

    def restore_workspace(self, tar_path: Path) -> None:
        """Unpack a carried `best_workspace.tar.gz` into `/workspace` without touching `./executable`.

        Because `/workspace/executable` in a fresh cleanroom container is the execute-only
        reference binary, we exclude `./executable` and `executable` during extraction so the
        reference oracle remains intact while all carried source files and `compile.sh` appear.
        """
        assert self.container_id is not None
        cmd = [
            self.executable,
            "exec",
            "-i",
            self.container_id,
            "tar",
            "-C",
            "/workspace",
            "-xzf",
            "-",
            "--exclude=./executable",
            "--exclude=executable",
        ]
        with Path(tar_path).open("rb") as fh:
            res = subprocess.run(cmd, stdin=fh, capture_output=True, text=True, errors="replace", timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to restore carried workspace from {tar_path}: {res.stderr.strip()}")

    def pack_submission(self, dest_tar: Path) -> Path:
        """Archive `/workspace` into ``dest_tar`` (`submission.tar.gz`), excluding `./executable`.

        ProgramBench's official evaluator deletes `./executable` before running `./compile.sh`
        anyway; excluding it at pack time also prevents accidentally leaking the reference binary
        into carried workspace snapshots.
        """
        assert self.container_id is not None
        dest = Path(dest_tar)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.executable,
            "exec",
            self.container_id,
            "tar",
            "-C",
            "/workspace",
            "--exclude=./executable",
            "--exclude=executable",
            "-czf",
            "-",
            ".",
        ]
        with dest.open("wb") as out:
            res = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE, timeout=300)
        if res.returncode != 0:
            dest.unlink(missing_ok=True)
            err = (res.stderr or b"").decode(errors="replace").strip()
            raise RuntimeError(f"Failed to pack submission tar: {err}")
        return dest

    def cleanup(self) -> None:
        if not self.container_id:
            return
        cid = self.container_id
        self.container_id = None
        for action in ("stop", "rm -f"):
            try:
                subprocess.run([self.executable, *action.split(), cid], capture_output=True, timeout=30)
            except Exception:
                pass


def evaluate_submission(
    task: TaskSpec,
    submission_tar: Path,
    *,
    docker_cpus: int = 8,
    branch_workers: int = 1,
    branch_retries: int = 1,
    explicit_submit: bool = True,
) -> EvalOutcome:
    """Score a `submission.tar.gz` using ProgramBench's official Evaluator API.

    Works for both ProgramLab (1,261 tasks, GHCR images + `Program-Lab/ProgramLab-Tests`)
    and upstream ProgramBench (200 tasks). Requires `programbench` installed in the worker
    environment and task definitions installed into `programbench.constants.TASKS_DIR`.
    """
    t0 = time.time()
    if not Path(submission_tar).exists() or Path(submission_tar).stat().st_size == 0:
        return EvalOutcome(
            compile_ok=False,
            passed=0,
            total=task.active_tests,
            score=0.0,
            error_code="no_submission",
            error_details="submission.tar.gz missing or empty",
            wall_seconds=round(time.time() - t0, 2),
            explicit_submit=explicit_submit,
        )

    # Configure ProgramBench module constants for this task's dataset (ProgramLab vs ProgramBench).
    # We update os.environ AND every module that imported DOCKER_ORG / HF_REPO_ID /
    # DOCKER_EXECUTABLE by value at import time (including blob_store.HF_REPO_ID and
    # eval.DOCKER_EXECUTABLE), serialized under _EVAL_ENV_LOCK so ProgramLab train and
    # ProgramBench eval can coexist cleanly in the same worker process.
    with _EVAL_ENV_LOCK:
        os.environ["PROGRAMBENCH_DOCKER_ORG"] = task.docker_org
        os.environ["PROGRAMBENCH_HF_REPO"] = task.hf_repo
        import programbench.constants as pb_const
        import programbench.eval.eval as pb_eval
        import programbench.utils.blob_store as pb_blob_store
        from programbench.utils import load_data as pb_load_data
        from programbench.utils.load_data import (
            get_active_branches,
            get_ignored_branches,
            get_ignored_tests,
            load_all_instances,
        )

        pb_const.DOCKER_ORG = task.docker_org
        pb_const.HF_REPO_ID = task.hf_repo
        pb_blob_store.HF_REPO_ID = task.hf_repo
        pb_const.DOCKER_EXECUTABLE = os.environ.get("PROGRAMBENCH_DOCKER_EXECUTABLE", pb_const.DOCKER_EXECUTABLE)
        pb_eval.DOCKER_EXECUTABLE = pb_const.DOCKER_EXECUTABLE

        all_instances = {i["instance_id"]: i for i in load_all_instances()}
        if task.instance_id not in all_instances:
            raise KeyError(
                f"Task {task.instance_id!r} not found in programbench TASKS_DIR ({pb_const.TASKS_DIR}). "
                "For ProgramLab tasks, unpack tasks.tar.gz into TASKS_DIR."
            )
        inst = all_instances[task.instance_id]
        active_branches = get_active_branches(inst)
        branches_data = inst.get("branches", {})
        tests_by_branch = {b: branches_data[b]["tests"] for b in active_branches if b in branches_data}
        ignored = get_ignored_tests(inst)
        ignored_branches = get_ignored_branches(inst)
        get_expected_fn = getattr(pb_load_data, "get_expected_tests", None)
        expected = get_expected_fn(inst) if callable(get_expected_fn) else None
        blob_dir = pb_blob_store.get_blob_dir(task.instance_id)

    eval_image_name, eval_image_tag = task.evaluator_image_and_tag
    disable_reruns = os.environ.get("PB_DISABLE_RERUNFAILURES", "1").strip().lower() not in {"0", "false", "no", "off"}

    class _SafeEvaluator(pb_eval.Evaluator):
        def _compile_executable(self, env, log_buf):
            super()._compile_executable(env, log_buf)
            if disable_reruns:
                # Guard against pytest-rerunfailures>=16.7 emitting <rerun> testcase entries
                # that programbench==1.2.4's JUnit parser misclassifies as passed (inflating
                # failing tests to 2/3 pass rate and tripling runtime).
                self._has_rerunfailures = False

    evaluator = _SafeEvaluator(
        image_name=eval_image_name,
        solution_branch="submission",
        submission_archive=Path(submission_tar),
        blob_dir=blob_dir,
        tests_branches=active_branches,
        remove_hashes=inst.get("eval_clean_hashes", []),
        image_tag=eval_image_tag,
        tests_by_branch=tests_by_branch,
        ignored_tests=ignored,
        ignored_branches=ignored_branches,
        instance_id=task.instance_id,
        docker_cpus=int(docker_cpus),
        branch_workers=max(1, int(branch_workers)),
        branch_retries=max(0, int(branch_retries)),
    )
    raw_res = evaluator.run()
    if expected is not None and hasattr(raw_res, "only_expected"):
        filtered = raw_res.only_expected(expected).without_ignored(ignored)
    else:
        filtered = raw_res.without_ignored(ignored)
    # Deduplicate by full_name (keeping the final attempt per test) in case any JUnit XML
    # contains multiple entries for the same test (e.g. rerunfailures plugin).
    deduped = list({t.full_name: t for t in filtered}.values())
    branch_errors = getattr(raw_res, "test_branch_errors", None) or {}
    error_code = raw_res.error_code
    error_details = raw_res.error_details or ""
    if error_code is None and len(deduped) == 0 and branch_errors:
        sample_errs = []
        for b_name, errs in list(branch_errors.items())[:3]:
            codes = ",".join(getattr(e, "error_code", str(e)) for e in (errs or []))
            sample_errs.append(f"{b_name}:{codes}")
        error_code = "all_branches_failed"
        error_details = f"0 test results across {len(branch_errors)} failed branch(es): " + "; ".join(sample_errs)
        print(f"[pb_env] WARNING {task.instance_id}: {error_details}", flush=True)
    compile_ok = raw_res.error_code is None and (raw_res.executable_hash is not None or len(deduped) > 0)
    total = len(deduped) if len(deduped) > 0 else task.active_tests
    passed = sum(1 for t in deduped if t.is_resolved) if compile_ok else 0
    score = (passed / total) if (compile_ok and total > 0) else 0.0
    return EvalOutcome(
        compile_ok=compile_ok,
        passed=passed,
        total=total,
        score=float(score),
        error_code=error_code,
        error_details=error_details[:500] if error_details else None,
        wall_seconds=round(time.time() - t0, 2),
        explicit_submit=explicit_submit,
    )


def build_temp_work_dir(prefix: str = "pb_rime_") -> Path:
    base = os.environ.get("PB_WORK_TMPDIR", "").strip() or os.environ.get("TMPDIR", "").strip() or "/tmp"
    Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def cleanup_dir(path: Path | None) -> None:
    if path is not None:
        shutil.rmtree(path, ignore_errors=True)
