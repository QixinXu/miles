"""Grid longest-path environment (pure Python, no third-party dependencies).

The task: a square grid with walls, S in the bottom-left corner and G in the
top-right corner. The model edits a valid S-G path with tools so that it
becomes strictly longer. Snake rule: S and G have exactly one marked
neighbour, every * cell exactly two, and all marked cells lie on the one S-G
path. Path length (steps) = number of * cells + 1.

All user-visible text (prompt, tool results, nudges, submit feedback) is
copied from the reference traces, and the replay test
(tests/test_replay_traces.py) checks it byte for byte against them. Coordinates
in every user-visible string are 1-based (row, column); internally cells are
0-based (r, c) tuples.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from collections.abc import Iterable
from typing import Any

Cell = tuple[int, int]

# Order matters: getNeighbours prints up, down, left, right.
DIRS: tuple[tuple[str, int, int], ...] = (("up", -1, 0), ("down", 1, 0), ("left", 0, -1), ("right", 0, 1))

DEFAULT_MAX_SUBMITS = 4
DEFAULT_MAX_CALLS = 400
DEFAULT_MAX_NUDGES = 5


# --------------------------------------------------------------------------- grid


class Grid:
    """Walls plus the fixed S (bottom-left) and G (top-right) corners."""

    def __init__(self, walls: Iterable[str]):
        self.walls = [str(row) for row in walls]
        self.n = len(self.walls)
        if any(len(row) != self.n for row in self.walls):
            raise ValueError("grid must be square")
        self.S: Cell = (self.n - 1, 0)
        self.G: Cell = (0, self.n - 1)
        if self.is_wall(self.S) or self.is_wall(self.G):
            raise ValueError("S and G must be free cells")

    def in_bounds(self, v: Cell) -> bool:
        return 0 <= v[0] < self.n and 0 <= v[1] < self.n

    def is_wall(self, v: Cell) -> bool:
        return self.walls[v[0]][v[1]] == "#"

    def neighbours(self, v: Cell) -> list[Cell]:
        out = []
        for _, dr, dc in DIRS:
            u = (v[0] + dr, v[1] + dc)
            if self.in_bounds(u):
                out.append(u)
        return out

    def free_cells(self) -> list[Cell]:
        return [(r, c) for r in range(self.n) for c in range(self.n) if not self.is_wall((r, c))]

    def char(self, v: Cell, marked: set[Cell]) -> str:
        if v == self.S:
            return "S"
        if v == self.G:
            return "G"
        if self.is_wall(v):
            return "#"
        return "*" if v in marked else "."


def render(grid: Grid, marked: set[Cell]) -> str:
    """The grid block used in the prompt and by printGrid()."""
    lines = ["  " + "".join(f"{c:>3}" for c in range(1, grid.n + 1))]
    for r in range(grid.n):
        lines.append(f"{r + 1:>2}" + "".join(f"{grid.char((r, c), marked):>3}" for c in range(grid.n)))
    return "\n".join(lines)


def fmt_rc(v: Cell) -> str:
    return f"row {v[0] + 1}, column {v[1] + 1}"


def fmt_pair(v: Cell) -> str:
    return f"({v[0] + 1},{v[1] + 1})"


# --------------------------------------------------------------------------- checking


@dataclass
class CheckResult:
    valid: bool
    length: int | None
    reason: str | None  # end_degree | touches | dead_end | extra_pieces
    where: Cell | None  # 0-based

    def message(self) -> str:
        if self.valid:
            return f"a valid path of length {self.length}"
        w = fmt_rc(self.where) if self.where else ""
        return {
            "end_degree": f"invalid: S or G ({w}) does not have exactly one marked neighbour",
            "touches": f"invalid: the path touches itself: the * at {w} has more than two marked neighbours",
            "dead_end": f"invalid: the path is broken: the * at {w} has fewer than two marked neighbours",
            "extra_pieces": f"invalid: some marked cells (e.g. {w}) are not on the path from S to G",
        }[self.reason]


def check_path(grid: Grid, marked: set[Cell]) -> CheckResult:
    """Validate the marked cells (S and G are always marked).

    Order of checks (matches every submission in the reference traces):
    S then G degree; then a row-major scan of * cells for the first one with
    more (touches) or fewer (dead_end) than two marked neighbours; then
    connectivity from S (extra_pieces, reported at the row-major first cell).
    """
    M = set(marked) | {grid.S, grid.G}

    def deg(v: Cell) -> int:
        return sum(u in M for u in grid.neighbours(v))

    for v in (grid.S, grid.G):
        if deg(v) != 1:
            return CheckResult(False, None, "end_degree", v)
    for r in range(grid.n):
        for c in range(grid.n):
            v = (r, c)
            if v in M and v not in (grid.S, grid.G):
                d = deg(v)
                if d > 2:
                    return CheckResult(False, None, "touches", v)
                if d < 2:
                    return CheckResult(False, None, "dead_end", v)
    seen, stack = {grid.S}, [grid.S]
    while stack:
        v = stack.pop()
        for u in grid.neighbours(v):
            if u in M and u not in seen:
                seen.add(u)
                stack.append(u)
    rest = M - seen
    if rest:
        return CheckResult(False, None, "extra_pieces", min(rest))
    return CheckResult(True, len(M) - 1, None, None)


def path_order(grid: Grid, marked: set[Cell]) -> list[Cell] | None:
    """Cells of a valid path in order from S to G (None if not a valid path)."""
    if not check_path(grid, marked).valid:
        return None
    M = set(marked) | {grid.S, grid.G}
    order, prev, cur = [grid.S], None, grid.S
    while cur != grid.G:
        nxt = [u for u in grid.neighbours(cur) if u in M and u != prev]
        prev, cur = cur, nxt[0]
        order.append(cur)
    return order


def walk_text(grid: Grid, marked: set[Cell]) -> str:
    """getPath(): follow the marked cells from S while the way on is unique."""
    M = set(marked) | {grid.S, grid.G}
    walk = [grid.S]
    seen = {grid.S}
    cur = grid.S
    stop = ""
    reached = False
    while True:
        cand = sorted(u for u in grid.neighbours(cur) if u in M and u not in seen)
        if not cand:
            stop = " The walk stops here: no next cell (no unvisited * neighbour)."
            break
        if len(cand) > 1:
            stop = " The walk stops here: more than one way on: " + ", ".join(fmt_pair(u) for u in cand) + "."
            break
        cur = cand[0]
        walk.append(cur)
        seen.add(cur)
        if cur == grid.G:
            reached = True
            break
    parts = []
    for v in walk:
        if v == grid.S:
            parts.append("S" + fmt_pair(v))
        elif v == grid.G:
            parts.append("G" + fmt_pair(v))
        else:
            parts.append(fmt_pair(v))
    text = "Path from S, cells as (row,column): " + " ".join(parts) + "."
    if reached:
        text += f" Reaches G in {len(walk) - 1} steps."
    else:
        text += stop
    rest = sorted(v for v in M if v not in seen and v not in (grid.S, grid.G))
    if rest:
        text += "\n* cells not on this walk: " + " ".join(fmt_pair(v) for v in rest)
    else:
        text += "\nEvery * cell is on this walk."
    return text


# --------------------------------------------------------------------------- prompts

_RULES = (
    "Here is a {n}x{n} grid. Each cell is one character; cells are separated by spaces. Row 1 is the top row, "
    "column 1 the leftmost column. The numbers above the grid and at the left of each row are column and row "
    "numbers, not cells.\n"
    "  #  wall\n"
    "  .  free cell\n"
    "  S  start (bottom-left corner)\n"
    "  G  goal (top-right corner)\n"
    "  *  a cell on the path\n"
    "\n"
    "A path goes from S to G through side-adjacent cells (up, down, left or right; no diagonal steps) and never "
    'enters a wall. It must never touch itself. Precisely: call S, G and every * cell "marked". Then S and G '
    "must each have exactly one marked neighbour, every * cell must have exactly two marked neighbours (the cells "
    "just before and after it on the path), and all marked cells must lie on the one path from S to G. The length "
    "of a path is its number of steps, which is the number of * cells plus 1."
)

_TASK = (
    "Edit this path to make it strictly longer than {L} steps, and make the increase as large as you can. You may "
    "reroute any part of it. You cannot write the grid yourself: you change it only with the tools. toggle(row, "
    "col) turns a free cell . into a path cell * or a path cell * back into a free cell .; walls, S and G cannot be "
    "changed. getCell, getNeighbours and printGrid show you the current grid. getPath() lists the current path's "
    "cells in order from S. When you are done, call submit(): it checks the current grid and tells you whether the "
    "path is valid and its length. You can submit at most {k} times, and your result is your longest valid "
    "submission. A path that is not longer than {L} steps counts as a failure, the same as an invalid path. If you "
    "stop without submitting, the grid as you left it is submitted."
)


def last_turn_summary(best_valid: int | None, given_len: int) -> str:
    """One sentence about the previous turn's result (turn >= 2)."""
    if best_valid is None:
        return "Last turn none of your submissions was a valid path."
    if best_valid > given_len:
        return f"Last turn your longest valid submission was {best_valid} steps."
    return f"Last turn your longest valid submission was {best_valid} steps, not longer than the {given_len}-step path you were given."


def build_prompt(
    grid: Grid,
    path_cells: set[Cell],
    length: int,
    *,
    turn: int = 1,
    total_turns: int = 1,
    last_summary: str | None = None,
    max_submits: int = DEFAULT_MAX_SUBMITS,
) -> str:
    """User prompt of one turn. Turn 1 shows the start path; later turns show the
    chain's longest valid path so far, preceded by a turn line and last_summary."""
    if turn <= 1:
        head = f"Here is a valid path from S to G (length {length}):"
    else:
        head = f"This is turn {turn} of {total_turns}. {last_summary} Here is the longest valid path you have found so far (length {length}):"
    return "\n\n".join(
        [
            _RULES.format(n=grid.n),
            head,
            render(grid, path_cells),
            _TASK.format(L=length, k=max_submits),
        ]
    )


def nudge_text(submits_left: int) -> str:
    s = "submission" if submits_left == 1 else "submissions"
    return f"You still have {submits_left} {s} left. Keep working on a longer valid path with the tools, and submit it when you have one."


# Function schemas handed to the chat template. The reference traces do not
# record them; names and argument names are the ones the models called.
def _rc_params(what: str) -> dict:
    return {
        "type": "object",
        "properties": {
            "row": {"type": "integer", "description": f"Row of the {what} (1 = top row)."},
            "col": {"type": "integer", "description": f"Column of the {what} (1 = leftmost column)."},
        },
        "required": ["row", "col"],
    }


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "toggle",
            "description": "Turn a free cell . into a path cell *, or a path cell * back into a free cell .. Walls, S and G cannot be changed.",
            "parameters": _rc_params("cell to toggle"),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "getCell",
            "description": "Return the character of one cell of the current grid.",
            "parameters": _rc_params("cell"),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "getNeighbours",
            "description": "Return the up, down, left and right neighbours of a cell in the current grid.",
            "parameters": _rc_params("cell"),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "printGrid",
            "description": "Print the current grid.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "getPath",
            "description": "List the current path's cells in order from S.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Check the current grid and report whether the path is valid and its length.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


# --------------------------------------------------------------------------- episode


@dataclass
class Submission:
    valid: bool
    length: int | None
    reason: str | None
    where: Cell | None
    implicit: bool
    marked: list[Cell]


@dataclass
class GridEpisode:
    """One turn: the model edits `start` (a valid path) with the tools.

    shown_len is the length of the path the model was given; a submission
    counts only if it is valid and strictly longer. oracle_len (optional)
    ends the turn early when a longest possible path is submitted.
    """

    grid: Grid
    start: set[Cell]
    shown_len: int
    oracle_len: int | None = None
    max_submits: int = DEFAULT_MAX_SUBMITS
    max_calls: int = DEFAULT_MAX_CALLS
    implicit_submit: bool = True  # False (training): a turn that ends without an explicit submit scores nothing
    marked: set[Cell] = field(init=False)
    submissions: list[Submission] = field(default_factory=list, init=False)
    n_calls: int = field(default=0, init=False)
    calls: dict[str, int] = field(default_factory=dict, init=False)
    toggles: int = field(default=0, init=False)
    done: bool = field(default=False, init=False)
    end: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.marked = {v for v in self.start if v not in (self.grid.S, self.grid.G)}

    # ---- results
    @property
    def submits_left(self) -> int:
        return self.max_submits - sum(not s.implicit for s in self.submissions)

    @property
    def best_len(self) -> int | None:
        lens = [s.length for s in self.submissions if s.valid]
        return max(lens) if lens else None

    @property
    def best_path(self) -> set[Cell] | None:
        best = None
        for s in self.submissions:
            if s.valid and (best is None or s.length > best.length):
                best = s
        return set(best.marked) | {self.grid.S, self.grid.G} if best else None

    @property
    def longer(self) -> bool:
        return self.best_len is not None and self.best_len > self.shown_len

    # ---- tool dispatch
    def _cell_arg(self, args: dict) -> Cell | str:
        try:
            r, c = int(args["row"]), int(args["col"])
        except (KeyError, TypeError, ValueError):
            return "error: this tool needs integer arguments row and col"
        v = (r - 1, c - 1)
        if not self.grid.in_bounds(v):
            return f"error: (row {r}, column {c}) is outside the grid: rows and columns go from 1 to {self.grid.n}"
        return v

    def call(self, name: str, args: dict | None) -> str:
        """Run one tool call and return its result text."""
        if self.done:
            return "error: the episode is over"
        args = args or {}
        self.n_calls += 1
        self.calls[name] = self.calls.get(name, 0) + 1
        if name == "toggle":
            v = self._cell_arg(args)
            if isinstance(v, str):
                return v
            ch = self.grid.char(v, self.marked)
            if ch in ("#", "S", "G"):
                return f"error: ({fmt_rc(v)}) is {ch}, which cannot be toggled"
            self.toggles += 1
            if v in self.marked:
                self.marked.discard(v)
                return f"({fmt_rc(v)}) is now ."
            self.marked.add(v)
            return f"({fmt_rc(v)}) is now *"
        if name == "getCell":
            v = self._cell_arg(args)
            return v if isinstance(v, str) else self.grid.char(v, self.marked)
        if name == "getNeighbours":
            v = self._cell_arg(args)
            if isinstance(v, str):
                return v
            lines = []
            for label, dr, dc in DIRS:
                u = (v[0] + dr, v[1] + dc)
                if self.grid.in_bounds(u):
                    lines.append(f"{label} ({fmt_rc(u)}): {self.grid.char(u, self.marked)}")
                else:
                    lines.append(f"{label}: outside the grid")
            return "\n".join(lines)
        if name == "printGrid":
            return "Current grid:\n" + render(self.grid, self.marked)
        if name == "getPath":
            return walk_text(self.grid, self.marked)
        if name == "submit":
            return self._submit(implicit=False)
        return f"error: unknown tool {name!r}; the tools are " + ", ".join(TOOL_NAMES)

    def _submit(self, implicit: bool) -> str:
        res = check_path(self.grid, self.marked)
        self.submissions.append(Submission(res.valid, res.length, res.reason, res.where, implicit, sorted(self.marked)))
        left = self.submits_left
        if res.valid and res.length > self.shown_len:
            if self.oracle_len is not None and res.length >= self.oracle_len:
                self._finish("optimum")
                return f"{res.message()}. That is a longest possible path on this grid, so the episode is over."
            text = f"{res.message()}. Submissions left: {left}."
        elif res.valid:
            text = f"{res.message()}, but not longer than the path you were given ({self.shown_len}), so it counts as a failure. Submissions left: {left}."
        else:
            text = f"{res.message()}. Submissions left: {left}."
        if left <= 0 and not implicit:
            self._finish("submits_used")
            text += " The episode is over."
        return text

    def _finish(self, reason: str) -> None:
        if not self.done:
            self.done = True
            self.end = reason

    def close(self, reason: str) -> None:
        """End the turn for an external reason (budget, call_limit, stopped, ...).
        If the model never submitted (and implicit_submit is on), the grid as it stands is submitted."""
        if self.done:
            return
        if self.implicit_submit and not any(not s.implicit for s in self.submissions):
            self._submit(implicit=True)
        self._finish(reason)

    def summary(self) -> dict[str, Any]:
        return {
            "shown_len": self.shown_len,
            "best_len": self.best_len,
            "longer": self.longer,
            "end": self.end,
            "n_calls": self.n_calls,
            "calls": dict(self.calls),
            "toggles": self.toggles,
            "submissions": [
                {
                    "valid": s.valid,
                    "length": s.length,
                    "reason": s.reason,
                    "where": list(s.where) if s.where else None,
                    "implicit": s.implicit,
                }
                for s in self.submissions
            ],
        }


# --------------------------------------------------------------------------- tool-call parsing


def parse_tool_calls(text: str) -> list[tuple[str, dict]]:
    """Parse Qwen3.5 XML tool calls:

    <tool_call>
    <function=toggle>
    <parameter=row>
    3
    </parameter>
    ...
    </function>
    </tool_call>

    Returns [(name, args)]. Integer-looking values become ints. A malformed
    block yields ("", {"_raw": block}) so the caller can report an error.
    """
    calls: list[tuple[str, dict]] = []
    pos = 0
    while True:
        i = text.find("<tool_call>", pos)
        if i < 0:
            break
        j = text.find("</tool_call>", i)
        block = text[i + len("<tool_call>") : (j if j >= 0 else len(text))]
        pos = j + len("</tool_call>") if j >= 0 else len(text)
        fi = block.find("<function=")
        if fi < 0:
            calls.append(("", {"_raw": block.strip()}))
            continue
        fe = block.find(">", fi)
        name = block[fi + len("<function=") : fe].strip()
        args: dict[str, Any] = {}
        ppos = fe
        while True:
            pi = block.find("<parameter=", ppos)
            if pi < 0:
                break
            pe = block.find(">", pi)
            pname = block[pi + len("<parameter=") : pe].strip()
            pend = block.find("</parameter>", pe)
            raw = block[pe + 1 : (pend if pend >= 0 else len(block))].strip("\n")
            val: Any = raw.strip()
            try:
                val = int(val)
            except ValueError:
                try:
                    val = json.loads(val)
                except (ValueError, TypeError):
                    pass
            args[pname] = val
            ppos = pend + len("</parameter>") if pend >= 0 else len(block)
        calls.append((name, args))
        if j < 0:
            break
    return calls
