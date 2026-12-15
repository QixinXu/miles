"""Where in the ACT context the 4B submits, from offline-eval transcripts (to choose the training budget).

  python submit_positions.py --episodes RUN/episodes_memory.jsonl [...] --out-json STATS.json [--out-png FIG.png]
  python submit_positions.py --from-json STATS.json --out-png FIG.png     (plot only; needs matplotlib)

Per episode (token positions = context tokens up to the end of the assistant message holding the call):
  first   position of the 1st explicit submit
  second  position of the 2nd explicit submit (= where the episode would end with "2 submits, else budget")
  success position of the first submit that returned a valid, longer path
Episodes where an event never happens are censored at their end (budget 64k, 4 submits, 400 calls, or no
more tool calls). Also: how often a chain has reached the optimum by turn t (streams that stop early).
"""
import argparse
import bisect
import gzip
import json
from concurrent.futures import ProcessPoolExecutor

TOK = None


def _init(path):
    global TOK
    from transformers import AutoTokenizer

    TOK = AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def positions(row):
    text = gzip.open(row["transcript"], "rt").read()
    starts = [a for a, _ in TOK(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
    total = len(starts)
    subs = [s for s in row["submissions"] if not s["implicit"]]
    pos, off = [], 0
    for part in text.split("<|im_start|>"):
        if part.startswith("assistant\n"):
            end = off + len(part)
            for _ in range(part.count("<function=submit>")):
                pos.append(bisect.bisect_left(starts, end))
        off += len(part) + len("<|im_start|>")
    succ = None
    for p, s in zip(pos, subs):
        if s["valid"] and s["length"] > row["shown_len"]:
            succ = p
            break
    return {"total": total, "sub_pos": pos, "success": succ, "longer": row["longer"], "end": row["end"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", default=[])
    ap.add_argument("--from-json", default="")
    ap.add_argument("--tokenizer", default="/data/user_data/qixinx/Qwen3.5-4B")
    ap.add_argument("--out-png", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    if a.from_json:
        d = json.load(open(a.from_json))
        return plot(d["per_episode"], a.out_png)
    rows = [json.loads(line) for p in a.episodes for line in open(p) if line.strip()]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.tokenizer,)) as ex:
        res = list(ex.map(positions, rows, chunksize=8))
    n = len(res)
    first = [r["sub_pos"][0] for r in res if len(r["sub_pos"]) >= 1]
    second = [r["sub_pos"][1] for r in res if len(r["sub_pos"]) >= 2]
    succ = [r["success"] for r in res if r["success"] is not None]
    n_longer = sum(r["longer"] for r in res)
    cuts = [16384, 20480, 24576, 28672, 32768, 40960, 49152, 65536]
    table = []
    for c in cuts:
        table.append({
            "cut": c,
            "first_before": sum(x <= c for x in first) / n,
            "second_before": sum(x <= c for x in second) / n,
            "success_before": sum(x <= c for x in succ) / max(1, len(succ)),
            "longer_rate": sum(x <= c for x in succ) / n,
        })
    # streams that reach the optimum by turn t
    chains = {}
    for r in rows:
        chains.setdefault((r["grid"], r["chain"]), {})[r["turn"]] = r["chain_best_len"] >= r["oracle_len"]
    reach = {t: sum(any(v for tt, v in ch.items() if tt <= t) for ch in chains.values()) / len(chains) for t in (4, 8, 12, 15, 30)}
    stats = {
        "episodes": n, "chains": len(chains), "with_1_submit": len(first) / n, "with_2_submits": len(second) / n,
        "longer": n_longer, "longer_via_explicit_submit": len(succ), "table": table, "reach_optimum_by_turn": reach,
        "ends": {e: sum(r["end"] == e for r in res) for e in sorted({r["end"] for r in res})},
    }
    print(json.dumps(stats, indent=1))
    if a.out_json:
        json.dump({"stats": stats, "per_episode": res}, open(a.out_json, "w"))
    if a.out_png:
        plot(res, a.out_png)


def plot(res, out_png):
    n = len(res)
    first = [r["sub_pos"][0] for r in res if len(r["sub_pos"]) >= 1]
    second = [r["sub_pos"][1] for r in res if len(r["sub_pos"]) >= 2]
    succ = [r["success"] for r in res if r["success"] is not None]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = 1000
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    series = [
        ("1st submit", sorted(first), "#2a78d6"),
        ("2nd submit (episode end with 2 submits)", sorted(second), "#eb6834"),
        ("submit that made the path longer", sorted(succ), "#1baf7a"),
    ]
    for label, xs, col in series:
        denom = n if "longer" not in label else len(succ)
        ys = [(i + 1) / denom * 100 for i in range(len(xs))]
        ax.step([0] + [x / k for x in xs], [0] + ys, where="post", color=col, lw=2, label=f"{label} (n={len(xs)})")
        ax.annotate(f"{ys[-1]:.0f}%", (xs[-1] / k, ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color="#52514e")
    for c in (20480, 32768, 49152):
        ax.axvline(c / k, color="#b9b8b2", lw=1, ls="--", zorder=0)
        ax.text(c / k, 101, f"{c // 1024}k", ha="center", va="bottom", fontsize=8, color="#52514e")
    ax.set_xlim(0, 66)
    ax.set_ylim(0, 100)
    ax.set_xlabel("context tokens (k) at the submit", color="#52514e")
    ax.set_ylabel("% of episodes (green: % of longer submits)", color="#52514e")
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b9b8b2")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"4B, 64k budget, memory v4: where submits happen ({n} episodes, 12 grids x 3 chains)", fontsize=10, loc="left", pad=16)
    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    print("wrote", out_png)


if __name__ == "__main__":
    main()
