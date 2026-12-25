"""Build Miles prompt stream JSONL files from ProgramLab instances.jsonl or ProgramBench task IDs.

Each output line is a Miles prompt record:
  {"prompt": "<instance_id>", "metadata": {"split": ..., "turns": ..., "task": {...}}}

Example (ProgramLab easy training pool, strictly excluding ProgramBench held-out repos):
  python examples/programbench/make_train_data.py \
      --instances /path/to/ProgramLab/instances.jsonl \
      --dataset programlab \
      --difficulty easy \
      --max-loc 5000 \
      --turns 8 \
      --out examples/programbench/data/programlab_easy_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def _load_id_list(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return {
        ln.strip()
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }


def _repo_key(instance_id: str, repo: str = "") -> str:
    if repo:
        return repo.strip().lower()
    return instance_id.split(".", 1)[0].replace("__", "/").lower()


def build_stream_row(
    rec: dict[str, Any],
    *,
    dataset: str,
    split: str,
    turns: int,
    docker_org: str = "",
    hf_repo: str = "",
) -> dict[str, Any]:
    iid = str(rec["instance_id"])
    default_org = "ghcr.io/programlab-agent" if dataset == "programlab" else "programbench"
    default_hf = "Program-Lab/ProgramLab-Tests" if dataset == "programlab" else "programbench/ProgramBench-Tests"
    task = {
        "instance_id": iid,
        "dataset": dataset,
        "docker_org": docker_org or default_org,
        "hf_repo": hf_repo or default_hf,
        "image": rec.get("image") or "",
        "difficulty": rec.get("difficulty") or "",
        "language": rec.get("language") or "",
        "loc": int(rec.get("loc") or 0),
        "active_tests": int(rec.get("active_tests") or 0),
        "repo": rec.get("repo") or "",
    }
    return {
        "prompt": iid,
        "metadata": {
            "split": split,
            "turns": int(turns),
            "task": task,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ProgramBench / ProgramLab Miles prompt streams.")
    ap.add_argument("--instances", type=Path, help="Path to ProgramLab instances.jsonl")
    ap.add_argument("--id-list", type=Path, help="Plaintext list of instance_ids (e.g. ProgramBench subset50.txt)")
    ap.add_argument("--dataset", choices=("programlab", "programbench"), default="programlab")
    ap.add_argument("--split", default="train")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--difficulty", nargs="*", default=None, help="Filter difficulties (e.g. easy medium)")
    ap.add_argument("--language", nargs="*", default=None, help="Filter languages (e.g. go rs cpp)")
    ap.add_argument("--max-loc", type=int, default=0, help="Keep tasks with loc <= max-loc (0 = no cap)")
    ap.add_argument("--min-tests", type=int, default=0, help="Keep tasks with active_tests >= min-tests")
    ap.add_argument("--max-tests", type=int, default=0, help="Keep tasks with active_tests <= max-tests")
    ap.add_argument("--exclude-ids", type=Path, default=None, help="File of instance_ids whose repos are excluded")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on emitted rows after shuffle (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if not args.instances and not args.id_list:
        ap.error("Provide either --instances (JSONL) or --id-list (plaintext instance IDs).")

    raw_rows: list[dict[str, Any]] = []
    if args.instances:
        for line in args.instances.read_text().splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))
    if args.id_list:
        for iid in sorted(_load_id_list(args.id_list)):
            raw_rows.append({"instance_id": iid})

    excluded = _load_id_list(args.exclude_ids)
    excluded_repos = {_repo_key(x) for x in excluded}
    diff_set = set(args.difficulty) if args.difficulty else None
    lang_set = set(args.language) if args.language else None

    kept: list[dict[str, Any]] = []
    for r in raw_rows:
        iid = str(r["instance_id"])
        if iid in excluded or _repo_key(iid, str(r.get("repo") or "")) in excluded_repos:
            continue
        if diff_set and r.get("difficulty") not in diff_set:
            continue
        if lang_set and r.get("language") not in lang_set:
            continue
        if args.max_loc > 0 and int(r.get("loc") or 0) > args.max_loc:
            continue
        if args.min_tests > 0 and int(r.get("active_tests") or 0) < args.min_tests:
            continue
        if args.max_tests > 0 and int(r.get("active_tests") or 0) > args.max_tests:
            continue
        kept.append(
            build_stream_row(
                r,
                dataset=args.dataset,
                split=args.split,
                turns=args.turns,
            )
        )

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    if args.limit > 0:
        kept = kept[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for row in kept:
            fh.write(json.dumps(row) + "\n")
    print(f"Wrote {len(kept)} streams -> {args.out}")


if __name__ == "__main__":
    main()
