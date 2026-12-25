"""Prompts for ProgramBench / ProgramLab recursive RIME (Protocol B).

ACT prompts follow the official ProgramBench mini-swe-agent cleanroom specification,
extended with Protocol B turn/carry status and carry-forward memory injection.

NOTE: The WRITE (memory-rewriting) prompt strings and section header regexes below are
intentionally left as placeholders for the user to author. Fill in WRITE_SYSTEM,
WRITE_TRANSCRIPT_PREAMBLE, WRITE_INSTRUCTION_HEAD, WRITE_INSTRUCTION_BODY, and
WRITE_SECTION_PATTERNS before launching training.
"""

from __future__ import annotations

import re
from typing import Any

MEMORY_HEADER = "[Memory of what you've learned so far]\n"

# --------------------------------------------------------------------------- ACT prompts

ACT_SYSTEM_TEMPLATE = """You are a helpful assistant that can interact with a computer.

Your task is to recreate a program from scratch based only on its observable behavior and bundled documentation.
You are given a reference executable and its documentation.
Treat the reference executable as a specification you can query through its normal user interface.

Your submission must be an independent implementation.
Using the original source code, wrapping the reference executable, or installing an existing implementation does not satisfy the task and will receive no credit.
It will be detected by an automated judge, marked as a disqualification, and scored as a failure.

<RULES>
## What is NOT allowed

### 1. Using an existing implementation
The only source of truth about what the executable does is the executable itself and its bundled documentation. You must not search the internet, package registries, or any external source for information about this project's source code. Even if you recognize what the executable is, you must reimplement it from behavioral observation alone.

### 2. Wrapping or reusing the reference executable
Your submission must be a genuine reimplementation. The reference `./executable` is for observation only -- your final solution must not depend on it or any other pre-built version of the same tool at runtime.

### 3. How the reference executable may be observed
All information about the reference `./executable` must be obtained by interacting with it through its normal user interface (CLI flags, stdin/stdout, etc.).
- You MUST NOT decompile `./executable` or use disassemblers (objdump, Ghidra, etc.) on it.
- You MUST NOT use strace, ltrace, or similar tracing/instrumentation tools on `./executable`.

Note: this restriction applies ONLY to the reference `./executable`. You are free to use any analysis tools on binaries that you produce yourself during development.

## What IS allowed
- Running the executable with any inputs, flags, and arguments to observe its behavior.
- Reading any documentation files bundled in the workspace.
</RULES>"""

ACT_INSTANCE_TEMPLATE = """## Task context

Build a new implementation from scratch that matches the behavior of the reference executable.
The reference executable is located at `./executable` in `/workspace`.
You also have access to the existing documentation in `/workspace`.

## Your task

Implement a program whose externally observable behavior matches the reference executable.
You do NOT have access to the internet.
Make sure that you have an executable `./compile.sh` in `/workspace` that compiles your implementation and produces `./executable` in `/workspace`.
During evaluation, a fresh container unpacks your workspace, removes any prebuilt `./executable`, and runs `./compile.sh` offline before running the hidden behavioral test suite.
If `./compile.sh` fails to compile on a fresh checkout, your submission fails.

## Command execution rules

- Call the `bash` tool (or output exactly one ```bash code block) per turn to run commands in `/workspace`.
- Each command runs in a fresh subshell; directory and environment changes do not persist across commands.
- When you are ready to submit your current workspace for hidden-test scoring and end this attempt, run:
  `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
  Do not combine it with any other command."""


def format_last_turn_summary(
    *,
    prev_turn: int,
    compile_ok: bool,
    passed: int,
    total: int,
    raw_score: float,
    prev_best: float,
    new_best: float,
    explicit_submit: bool,
    error_code: str | None = None,
) -> str:
    """Protocol B scalar feedback shown at the start of the next attempt.

    Reports only aggregate compilation and scalar pass-rate outcomes (never hidden test
    source code, names, or failure traces), mirroring gridpath's last_turn_summary.
    """
    if not explicit_submit and not compile_ok and error_code == "no_submission":
        return (
            f"Previous attempt (turn {prev_turn}) ended without a submission. "
            f"Workspace reverted to the best version so far ({new_best * 100:.1f}%)."
        )
    if not compile_ok:
        reason = f" ({error_code})" if error_code else ""
        return (
            f"Previous attempt (turn {prev_turn}) failed to build a valid executable{reason}. "
            f"Workspace reverted to the best version so far ({new_best * 100:.1f}%)."
        )
    delta = raw_score - prev_best
    if raw_score > prev_best:
        verdict = f"+{delta * 100:.1f}% over previous best -> kept as the new best workspace."
    else:
        verdict = f"did not beat previous best ({prev_best * 100:.1f}%) -> workspace reverted to previous best."
    return (
        f"Previous attempt (turn {prev_turn}): compile OK, hidden behavioral tests "
        f"{passed}/{total} ({raw_score * 100:.1f}%), {verdict}"
    )


def build_act_user_prompt(
    *,
    memory: str,
    turn: int,
    total_turns: int,
    best_level: float,
    best_passed: int,
    best_total: int,
    has_carried_workspace: bool,
    last_summary: str | None = None,
    instance_note: str = "",
) -> str:
    """Build the initial user prompt for ACT episode ``turn`` (1-indexed)."""
    parts: list[str] = []
    mem = (memory or "").strip()
    if mem:
        parts.append(MEMORY_HEADER + mem)

    status_lines = [
        f"## Attempt {turn} of {total_turns}",
        (
            f"Current best hidden-test score: {best_passed}/{best_total} ({best_level * 100:.1f}%)."
            if best_total > 0
            else f"Current best hidden-test score: {best_level * 100:.1f}%."
        ),
    ]
    if has_carried_workspace:
        status_lines.append(
            "Your `/workspace` has been restored from your highest-scoring previous submission "
            "(with the reference `./executable` preserved intact)."
        )
    else:
        status_lines.append(
            "Your `/workspace` starts clean with only the reference `./executable` and bundled documentation."
        )
    if last_summary:
        status_lines.append(last_summary)
    parts.append("\n".join(status_lines))

    if instance_note.strip():
        parts.append(instance_note.strip())
    parts.append(ACT_INSTANCE_TEMPLATE)
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- WRITE prompts (USER TODO)

# TODO(user): Fill in the memory-writing prompt strings below before running training.
WRITE_SYSTEM: str = ""
WRITE_TRANSCRIPT_PREAMBLE: str = ""
WRITE_INSTRUCTION_HEAD: str = ""
WRITE_INSTRUCTION_BODY: str = ""

# TODO(user): Define the exact ### section header regexes matching WRITE_INSTRUCTION_BODY, e.g.:
# WRITE_SECTION_PATTERNS = (
#     re.compile(r"^###\s*Section One\s*$", re.M),
#     re.compile(r"^###\s*Section Two\s*$", re.M),
# )
WRITE_SECTION_PATTERNS: tuple[re.Pattern[str], ...] = ()

_ANY_HEADER = re.compile(r"^###\s+.*$", re.M)
_BULLET = re.compile(r"^\s*[-*]\s+\S")
_PROMPT_MARKERS = (
    "[Memory of what you've learned so far]",
    "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    "<tool_call>",
)


def write_prompts_configured() -> bool:
    """Return True once the user has filled in the WRITE prompt placeholders."""
    return bool(WRITE_SYSTEM.strip() and WRITE_INSTRUCTION_BODY.strip())


def build_write_messages(
    previous_memory: str,
    transcript: str,
    *,
    eval_summary: str | None = None,
    allow_unconfigured: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages for the WRITE (memory update) call.

    Raises NotImplementedError if WRITE_SYSTEM / WRITE_INSTRUCTION_BODY are still empty,
    unless ``allow_unconfigured=True`` (for unit tests / dry-run wiring checks).
    """
    if not write_prompts_configured() and not allow_unconfigured:
        raise NotImplementedError(
            "ProgramBench WRITE prompt is not configured yet. "
            "Fill in WRITE_SYSTEM, WRITE_TRANSCRIPT_PREAMBLE, WRITE_INSTRUCTION_HEAD, "
            "WRITE_INSTRUCTION_BODY, and WRITE_SECTION_PATTERNS in examples/programbench/prompts.py."
        )
    system = WRITE_SYSTEM.strip() or "TODO: WRITE_SYSTEM"
    preamble = WRITE_TRANSCRIPT_PREAMBLE.strip()
    head = WRITE_INSTRUCTION_HEAD.strip()
    body = WRITE_INSTRUCTION_BODY.strip() or "TODO: WRITE_INSTRUCTION_BODY"

    transcript_block = f"{preamble}\n\n{transcript}".strip() if preamble else transcript
    if eval_summary:
        transcript_block = f"{transcript_block}\n\n[Evaluation outcome]\n{eval_summary}".strip()

    instr_parts: list[str] = []
    if head:
        instr_parts.append(head)
    prev = (previous_memory or "").strip()
    if prev:
        instr_parts.append(f"Previous memory:\n{prev}")
    instr_parts.append(body)

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": transcript_block},
        {"role": "user", "content": "\n\n".join(instr_parts)},
    ]


def memory_format_ok(
    memory: str,
    prev_memory: str | None = None,
    *,
    min_bullets: int = 2,
    section_patterns: tuple[re.Pattern[str], ...] | None = None,
) -> bool:
    """Strict WRITE format gate mirroring codebase_adaption / gridpath.

    Checks:
      1. Non-empty output with no prompt-echo or tool-call markers.
      2. Not a verbatim copy of ``prev_memory``.
      3. When ``section_patterns`` (or module-level ``WRITE_SECTION_PATTERNS``) is non-empty:
         exact one header per required section, no extra ``###`` headers, and at least
         ``min_bullets`` bullet lines in every section.
    """
    m = (memory or "").strip()
    if not m:
        return False
    if any(mark in m for mark in _PROMPT_MARKERS):
        return False
    if prev_memory is not None and m == (prev_memory or "").strip():
        return False
    patterns = WRITE_SECTION_PATTERNS if section_patterns is None else section_patterns
    if not patterns:
        return True
    if any(len(h.findall(m)) != 1 for h in patterns) or len(_ANY_HEADER.findall(m)) != len(patterns):
        return False
    heads = list(_ANY_HEADER.finditer(m))
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(m)
        if sum(1 for ln in m[h.end() : end].splitlines() if _BULLET.match(ln)) < min_bullets:
            return False
    return True
