"""Build grid longest-path datasets (JSONL, one record per grid = layout + start path).

Each layout yields two grids that share walls, oracle and start length and differ
only in the start path:
The start length is drawn first (room = oracle_len - len0, even, in
[--room-min, --room-max]); then
  adversarial   a sampled path of that length with a large escape (many start cells must be
                dropped before any longer path exists) and a low keep*;
  constructive  a path of the same length sharing as many cells as possible
                with a longest path (escape 1).

  # synthetic layouts (needs ortools)
  python gen_grids.py gen --n-layouts 200 --seed 0 --out data/syn_s0_200.jsonl --procs 8 --workers 2
  # the 36 reference grids (18 layouts) from the reference traces' index.json
  python gen_grids.py import-reference --index /path/to/index.json --out data/reference36.jsonl

Record fields: id, pair, kind, size, walls, n_walls, start (ordered S..G, 0-based
[r, c]), len0, oracle (ordered), oracle_len, shortest_len, keep_star, escape,
source, seed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grid_env import Grid, check_path, path_order  # noqa: E402


def random_walls(rng: random.Random, n: int, n_walls: int) -> list[str]:
    S, G = (n - 1, 0), (0, n - 1)
    cells = [(r, c) for r in range(n) for c in range(n) if (r, c) not in (S, G)]
    walls = set(rng.sample(cells, n_walls))
    return ["".join("#" if (r, c) in walls else "." for c in range(n)) for r in range(n)]


def _record(pair, kind, grid, start, oracle, oracle_len, short, keep, esc, source, seed):
    return {
        "id": f"{pair}-{kind[:3]}",
        "pair": pair,
        "kind": kind,
        "size": grid.n,
        "walls": grid.walls,
        "n_walls": sum(row.count("#") for row in grid.walls),
        "start": [list(v) for v in start],
        "len0": len(start) - 1,
        "oracle": [list(v) for v in oracle],
        "oracle_len": oracle_len,
        "shortest_len": short,
        "keep_star": round(keep, 4),
        "escape": esc,
        "source": source,
        "seed": seed,
    }


def make_layout(job: tuple) -> list[dict] | None:
    """One layout -> [adversarial, constructive] records, or None if rejected."""
    (seed, idx, n, wmin, wmax, k_cand, min_escape, room_min, room_max, workers, prefix) = job
    import grid_solver as gs

    rng = random.Random(seed * 1_000_003 + idx)
    for _attempt in range(20):
        grid = Grid(random_walls(rng, n, rng.randint(wmin, wmax)))
        short = gs.shortest_len(grid)
        if short is None:
            continue
        oracle, exact = gs.longest_path(grid, workers=workers)
        if oracle is None or not exact:
            continue
        olen = len(oracle) - 1
        if olen - short < room_min:
            continue
        # Start length first: room = oracle_len - len0, an even number in [room_min, room_max]
        # (every S-G path on the grid has the parity of the shortest one).
        hi_room = min(room_max, olen - short)
        room = rng.randint(room_min // 2, hi_room // 2) * 2
        L = olen - room
        # adversarial: candidates of exactly that length, keep the largest escape (then lowest keep*)
        cands = []
        for _ in range(k_cand):
            p = gs.sample_path(grid, rng, L, L, workers=workers)
            if p is None:
                continue
            esc = gs.escape(grid, set(p), workers=workers)
            if esc is not None:
                cands.append((esc, p))
        if not cands:
            continue
        top = max(e for e, _ in cands)
        if top < min_escape:
            continue
        best = None
        for esc, p in cands:
            if esc != top:
                continue
            keep = gs.keep_star(grid, set(p), olen, workers=workers)
            if best is None or keep < best[1]:
                best = (esc, keep, p)
        esc_a, keep_a, adv = best
        cons = gs.constructive_path(grid, oracle, L, workers=workers)
        if cons is None:
            continue
        esc_c = gs.escape(grid, set(cons), workers=workers)
        keep_c = gs.keep_star(grid, set(cons), olen, workers=workers)
        for path in (adv, cons):
            assert check_path(grid, set(path)).valid
        pair = f"{prefix}{seed}-{idx:05d}"
        src = "synthetic"
        return [
            _record(pair, "adversarial", grid, adv, oracle, olen, short, keep_a, esc_a, src, seed),
            _record(pair, "constructive", grid, cons, oracle, olen, short, keep_c, esc_c, src, seed),
        ]
    return None


def _safe_make_layout(job: tuple) -> list[dict] | None:
    """make_layout, with a solver failure on one layout (e.g. keep_star finding no longest path
    within its limit) rejecting that layout instead of aborting the whole run."""
    try:
        return make_layout(job)
    except Exception as e:
        print(f"[gen] layout {job[1]} rejected: {type(e).__name__}: {e}", flush=True)
        return None


def cmd_gen(a) -> None:
    jobs = [(a.seed, i, a.size, a.walls_min, a.walls_max, a.candidates, a.min_escape, a.room_min, a.room_max, a.workers, a.prefix) for i in range(a.n_layouts)]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done_pairs = set()
    if a.resume and out.exists():  # keep the finished layouts, run the rest (same seeds -> same layouts)
        done_pairs = {json.loads(line)["pair"] for line in open(out) if line.strip()}
        jobs = [j for j in jobs if f"{a.prefix}{a.seed}-{j[1]:05d}" not in done_pairs]
        print(f"[gen] resume: {len(done_pairs)} layouts already in {out}, {len(jobs)} to run", flush=True)
    t0, n_ok = time.time(), 0
    with open(out, "a" if done_pairs else "w") as fh, mp.get_context("spawn").Pool(a.procs) as pool:
        for i, recs in enumerate(pool.imap_unordered(_safe_make_layout, jobs)):
            if recs:
                n_ok += 1
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
            if (i + 1) % 10 == 0:
                print(f"[gen] {i + 1}/{len(jobs)} layouts done, {n_ok} kept, {time.time() - t0:.0f}s", flush=True)
    print(f"[gen] wrote {2 * n_ok} grids ({n_ok} layouts) to {out} in {time.time() - t0:.0f}s")


def cmd_import_reference(a) -> None:
    idx = json.load(open(a.index))
    grids = idx["runs"][0]["grids"]
    import grid_solver as gs

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for g in grids:
            grid = Grid(g["walls"])
            start = path_order(grid, {tuple(p) for p in g["p0"]})
            oracle = path_order(grid, {tuple(p) for p in g["oracle"]})
            assert start and oracle and len(start) - 1 == g["len0"] and len(oracle) - 1 == g["oracle_len"]
            rec = _record(
                f"ref-{g['pair']}",
                g["kind"],
                grid,
                start,
                oracle,
                g["oracle_len"],
                gs.shortest_len(grid),
                g["keep_star"],
                g["escape"],
                "reference",
                None,
            )
            rec["id"] = f"ref-{g['id']}"
            fh.write(json.dumps(rec) + "\n")
    print(f"[import] wrote {len(grids)} grids to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="sample synthetic layouts")
    g.add_argument("--n-layouts", type=int, required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--size", type=int, default=10)
    g.add_argument("--walls-min", type=int, default=10)
    g.add_argument("--walls-max", type=int, default=24)
    g.add_argument("--candidates", type=int, default=12, help="adversarial candidates sampled per layout")
    g.add_argument("--min-escape", type=int, default=3)
    g.add_argument("--room-min", type=int, default=6, help="min oracle_len - len0 of the start path")
    g.add_argument("--room-max", type=int, default=24, help="max oracle_len - len0 of the start path")
    g.add_argument("--workers", type=int, default=2, help="CP-SAT threads per solve")
    g.add_argument("--procs", type=int, default=4, help="layouts solved in parallel")
    g.add_argument("--prefix", default="syn")
    g.add_argument("--out", required=True)
    g.add_argument("--resume", action="store_true", help="append to --out, skipping layouts already in it")
    r = sub.add_parser("import-reference", help="convert the reference index.json grids")
    r.add_argument("--index", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gen": cmd_gen, "import-reference": cmd_import_reference}[a.cmd](a)


if __name__ == "__main__":
    main()
