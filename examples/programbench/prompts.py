"""Prompts for ProgramBench / ProgramLab recursive RIME (Protocol B).

ACT prompts follow the official ProgramBench mini-swe-agent cleanroom specification,
extended with Protocol B turn/carry status and carry-forward memory injection.

WRITE prompts follow the two-section codebase_adaption v3 + gridpath v4 memory-keeper
design (`### Specification & Behavior` and `### Attempts & Lessons`), tailored to
repeated cleanroom attempts on one target program with carried best workspace.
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


# --------------------------------------------------------------------------- WRITE prompts

WRITE_SYSTEM: str = (
    "You keep the running MEMORY for an agent that is recreating the same target program from scratch "
    "over several attempts. Each attempt starts in a fresh session from the highest-scoring /workspace "
    "found so far (with the reference ./executable and bundled documentation preserved intact) and sees "
    "nothing from earlier attempts except this memory and a scalar evaluation summary. At the end of each "
    "attempt you are given the PREVIOUS memory, the read-only transcript of the attempt that just finished, "
    "and its evaluation outcome, and you output the UPDATED memory.\n\n"
    "The memory is how the agent learns from its own experience: it records verified behavioral facts about "
    "the reference ./executable and workspace, what the agent built and tested, what raised or failed to "
    "raise the hidden-test score and why, and which gaps look worth probing next. Because the best workspace "
    "already carries the code forward and the agent improves by probing and coding itself in later turns, "
    "do NOT dump source code or write out code implementations in the memory: record concise specifications, "
    "diagnoses, and leads, and write each entry as what the agent did or observed."
)

WRITE_TRANSCRIPT_PREAMBLE: str = (
    "Below is the complete, read-only transcript of the agent's attempt that just finished, followed by "
    "its evaluation outcome. It is provided for reference only."
)

WRITE_INSTRUCTION_HEAD: str = (
    "Above is the entire transcript - the attempt is OVER. Do NOT continue it, do NOT run commands, "
    "do NOT output bash, and do NOT call any tool. Your ONLY job is to rewrite the memory based on the "
    "transcript and evaluation outcome.\n\n"
    "Reflect on the evaluation outcome before writing: if the submission compiled and beat the previous "
    "best hidden-test score, identify which behavioral features or fixes drove the gain so they are "
    "preserved and built upon; if it failed to compile, did not beat the previous best (and was reverted), "
    "or ended without submitting, diagnose the most likely root cause and record it as a lesson."
)

WRITE_INSTRUCTION_BODY: str = (
    "Update the running memory in EXACTLY these two sections:\n\n"
    "### Specification & Behavior\n"
    "One bullet per confirmed fact about THIS target program's observable behavior or build environment "
    "established in a transcript: CLI flags and subcommands, stdin/stdout/stderr formats, exit codes, "
    "edge cases and error messages, bundled docs, offline compilers/libraries available, and the file "
    "layout and ./compile.sh setup of the current best workspace. Never dump source code.\n\n"
    "### Attempts & Lessons\n"
    "One bullet per attempt or lesson: what the agent implemented or tested against ./executable, the "
    "evaluation outcome (compile OK or failure, hidden-test score passed/total, and whether it was kept "
    "as the new best or reverted), and the diagnosis or lesson (what worked, what failed and why, or "
    "probing checks worth repeating). End with concrete leads worth probing or implementing next, naming "
    "specific flags, input classes, or discrepancies to check against ./executable.\n\n"
    "Carry forward everything already confirmed in the previous memory; ADD this attempt's new findings "
    "and only revise an entry when THIS attempt gives direct evidence against it — do NOT delete a "
    "confirmed behavioral fact just because an attempt failed to beat the best score. Output ONLY the "
    "two sections."
)

WRITE_SECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^###\s*Specification\s*&\s*Behavior\s*$", re.M),
    re.compile(r"^###\s*Attempts\s*&\s*Lessons\s*$", re.M),
)

_ANY_HEADER = re.compile(r"^###\s+.*$", re.M)
_BULLET = re.compile(r"^\s*[-*]\s+\S")
_PROMPT_MARKERS = (
    "[Memory of what you've learned so far]",
    "Above is the entire transcript",
    "Update the running memory in EXACTLY",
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
