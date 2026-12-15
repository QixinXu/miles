"""Exact solvers for the grid longest-path task (OR-Tools CP-SAT).

Used offline to build datasets: longest path (oracle), start-path difficulty
metrics, and start-path sampling. Not needed at rollout/training time.

Model: one Boolean per free cell (marked or not). S and G are marked and have
exactly one marked neighbour; a marked * cell has exactly two. A
single-commodity flow from S forces every marked cell to be connected to S, so
the marked cells form exactly one simple S-G path that never touches itself.
Path length (steps) = marked cells - 1.

Metrics of a start path P (both match the reference data on all 36 grids):
  keep*  = the largest share of P's * cells that some longest path keeps.
  escape = the fewest P * cells that must be dropped before any strictly
           longer path exists (1 = a local edit can extend P).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from ortools.sat.python import cp_model

from grid_env import Cell, Grid, path_order


@dataclass
class PathModel:
    model: cp_model.CpModel
    x: dict[Cell, cp_model.IntVar]
    grid: Grid

    def length_expr(self):
        return sum(self.x.values()) - 1


def build_model(grid: Grid) -> PathModel:
    free = grid.free_cells()
    fs = set(free)
    m = cp_model.CpModel()
    x = {v: m.NewBoolVar(f"x{v[0]}_{v[1]}") for v in free}
    m.Add(x[grid.S] == 1)
    m.Add(x[grid.G] == 1)
    for v in free:
        nb = [x[u] for u in grid.neighbours(v) if u in fs]
        if v in (grid.S, grid.G):
            m.Add(sum(nb) == 1)
        else:
            m.Add(sum(nb) == 2).OnlyEnforceIf(x[v])
    N = len(free)
    f = {}
    for v in free:
        for u in grid.neighbours(v):
            if u in fs:
                f[v, u] = m.NewIntVar(0, N, f"f{v[0]}_{v[1]}_{u[0]}_{u[1]}")
                m.Add(f[v, u] <= N * x[v])
                m.Add(f[v, u] <= N * x[u])
    others = sum(x[w] for w in free if w != grid.S)
    for v in free:
        inflow = sum(f[u, v] for u in grid.neighbours(v) if u in fs)
        outflow = sum(f[v, u] for u in grid.neighbours(v) if u in fs)
        if v == grid.S:
            m.Add(outflow - inflow == others)
        else:
            m.Add(inflow - outflow == x[v])
    return PathModel(m, x, grid)


def _solve(pm: PathModel, workers: int, time_limit: float, seed: int = 0):
    s = cp_model.CpSolver()
    s.parameters.num_workers = workers
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.random_seed = seed
    st = s.Solve(pm.model)
    return s, st


def _cells(pm: PathModel, s: cp_model.CpSolver) -> set[Cell]:
    return {v for v, var in pm.x.items() if s.Value(var)}


def shortest_len(grid: Grid) -> int | None:
    """BFS distance S -> G (a shortest path never touches itself)."""
    dist = {grid.S: 0}
    q = deque([grid.S])
    while q:
        v = q.popleft()
        for u in grid.neighbours(v):
            if not grid.is_wall(u) and u not in dist:
                dist[u] = dist[v] + 1
                q.append(u)
    return dist.get(grid.G)


def longest_path(grid: Grid, workers: int = 4, time_limit: float = 300.0) -> tuple[list[Cell] | None, bool]:
    """(ordered longest path, proven optimal?)."""
    pm = build_model(grid)
    pm.model.Maximize(sum(pm.x.values()))
    s, st = _solve(pm, workers, time_limit)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, False
    return path_order(grid, _cells(pm, s)), st == cp_model.OPTIMAL


def keep_star(grid: Grid, start: set[Cell], oracle_len: int, workers: int = 4, time_limit: float = 120.0) -> float:
    stars = [v for v in start if v not in (grid.S, grid.G)]
    pm = build_model(grid)
    pm.model.Add(sum(pm.x.values()) == oracle_len + 1)
    pm.model.Maximize(sum(pm.x[v] for v in stars))
    s, st = _solve(pm, workers, time_limit)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("keep_star: no longest path found")
    return s.ObjectiveValue() / max(1, len(stars))


def escape(grid: Grid, start: set[Cell], workers: int = 4, time_limit: float = 120.0) -> int | None:
    """Fewest start * cells to drop before a strictly longer path exists (None if P is longest)."""
    stars = [v for v in start if v not in (grid.S, grid.G)]
    pm = build_model(grid)
    pm.model.Add(sum(pm.x.values()) >= len(start) + 1)
    pm.model.Minimize(sum(1 - pm.x[v] for v in stars))
    s, st = _solve(pm, workers, time_limit)
    if st == cp_model.INFEASIBLE:
        return None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("escape: solver gave up")
    return int(round(s.ObjectiveValue()))


def sample_path(
    grid: Grid,
    rng: random.Random,
    lo: int,
    hi: int,
    workers: int = 4,
    time_limit: float = 30.0,
) -> list[Cell] | None:
    """A path with length in [lo, hi], steered by random cell weights so that
    repeated calls give varied paths."""
    pm = build_model(grid)
    L = pm.length_expr()
    pm.model.Add(L >= lo)
    pm.model.Add(L <= hi)
    w = {v: rng.randint(-10, 10) for v in pm.x}
    pm.model.Maximize(sum(w[v] * pm.x[v] for v in pm.x))
    s, st = _solve(pm, workers, time_limit, seed=rng.randint(0, 2**31 - 1))
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return path_order(grid, _cells(pm, s))


def constructive_path(grid: Grid, oracle: list[Cell], length: int, workers: int = 4, time_limit: float = 60.0) -> list[Cell] | None:
    """A path of exactly `length` steps sharing as many * cells as possible with `oracle`."""
    pm = build_model(grid)
    pm.model.Add(pm.length_expr() == length)
    keep = [v for v in oracle if v not in (grid.S, grid.G)]
    pm.model.Maximize(sum(pm.x[v] for v in keep))
    s, st = _solve(pm, workers, time_limit)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return path_order(grid, _cells(pm, s))
