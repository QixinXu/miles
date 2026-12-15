"""Build miles prompt files (one row = one stream) for RIME on gridpath.

  python make_train_data.py train --grids data/syn_s200_400.jsonl --out data/train_streams.jsonl --turns 8
  python make_train_data.py heldout --grids data/reference36.jsonl --ids ref-g6,... --out data/heldout_streams.jsonl --turns 8

Row: {"prompt": [one user message naming the grid], "metadata": {"grid": <grid record>, "turns": T, "split": ...}}. The rollout
(gridpath_rollout.generate) reads only the metadata. train filters:
  - constructive starts must have escape 1 (the generator can emit a few with escape > 1);
  - layouts whose walls equal a held-out layout are dropped;
  - --keep FILE (optional): only grid ids listed in FILE (one per line), e.g. after a difficulty pilot.
Both start kinds of a layout are kept together, so the file stays half adversarial, half constructive.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF_IDS = "ref-g6,ref-g7,ref-g12,ref-g13,ref-g14,ref-g15,ref-g16,ref-g17,ref-g24,ref-g25,ref-g34,ref-g35"


def _load(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        out += [json.loads(line) for line in open(p) if line.strip()]
    return out


def _row(rec: dict, turns: int, split: str) -> dict:
    # miles' Dataset needs a message list when the model has a processor (Qwen3.5); the text is only a label
    prompt = [{"role": "user", "content": [{"type": "text", "text": f"gridpath stream: {rec['id']}"}]}]
    return {"prompt": prompt, "metadata": {"grid": rec, "turns": turns, "split": split}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split", choices=["train", "heldout"])
    ap.add_argument("--grids", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--ids", default="", help="heldout: comma-separated grid ids (default: the 12 reference grids)")
    ap.add_argument("--heldout-grids", default=str(HERE / "data" / "reference36.jsonl"), help="train: layouts to exclude")
    ap.add_argument("--keep", default="", help="train: file with the grid ids to keep")
    a = ap.parse_args()
    recs = _load(a.grids)
    if a.split == "heldout":
        ids = (a.ids or REF_IDS).split(",")
        by_id = {r["id"]: r for r in recs}
        rows = [_row(by_id[i], a.turns, "heldout") for i in ids]
    else:
        held = {tuple(r["walls"]) for r in _load([a.heldout_grids])}
        keep = {line.strip() for line in open(a.keep) if line.strip()} if a.keep else None
        by_pair = collections.defaultdict(list)
        for r in recs:
            by_pair[r["pair"]].append(r)
        rows, why = [], collections.Counter()
        for pair, rs in sorted(by_pair.items()):
            walls = tuple(rs[0]["walls"])
            if walls in held:
                why["heldout_layout"] += 1
                continue
            if any(r["kind"] == "constructive" and r.get("escape", 1) != 1 for r in rs):
                why["constructive_escape_gt1"] += 1
                continue
            if keep is not None and not all(r["id"] in keep for r in rs):
                why["not_in_keep"] += 1
                continue
            rows += [_row(r, a.turns, "train") for r in rs]
        print(f"[train] layouts {len(by_pair)} dropped {dict(why)}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    kinds = collections.Counter(r["metadata"]["grid"]["kind"] for r in rows)
    print(f"wrote {len(rows)} streams to {a.out} ({dict(kinds)}), {a.turns} episodes each")


if __name__ == "__main__":
    main()
