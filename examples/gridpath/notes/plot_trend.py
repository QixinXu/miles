"""Per-episode trend of gridpath chains: 4B settings vs the shared reference runs.

usage:
  python plot_trend.py OUT_PNG DATA_JSONL REF_INDEX_JSON ARM=EPISODES_JSONL [ARM=EPISODES_JSONL ...]

e.g. independent=.../episodes_independent.jsonl carry=.../episodes_carry.jsonl memory=...
Metric (same as offline_eval.py report): chain best after episode t,
(best - start length) / (optimum - start length), mean over chains per grid, then over grids;
independent uses the best of its first t episodes. Bands: 95% bootstrap CI over grids.
The x axis runs to the longest chain in the inputs; the reference runs have 15 episodes.
"""

import json
import random
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KINDS = ("adversarial", "constructive")
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
STYLE = {
    "4B independent": {"color": "#2a78d6", "lw": 2, "ls": "-", "marker": "o", "band": True},
    "4B carry": {"color": "#eb6834", "lw": 2, "ls": "-", "marker": "o", "band": True},
    "4B memory": {"color": "#1baf7a", "lw": 2, "ls": "-", "marker": "o", "band": True},
    "4B memory v4": {"color": "#7d55c7", "lw": 2, "ls": "-", "marker": "o", "band": True},
    "4B memory v4, Opus writes": {"color": "#2a78d6", "lw": 2, "ls": "-", "marker": "s", "band": True},
    "9B (131k)": {"color": "#8a8984", "lw": 1.5, "ls": (0, (5, 2)), "marker": None, "band": False},
    "35B-A3B (256k)": {"color": "#6b6a66", "lw": 1.5, "ls": (0, (2, 2)), "marker": None, "band": False},
    "gpt-oss-120b (128k)": {"color": "#3d3c39", "lw": 1.5, "ls": (0, (6, 2, 1, 2)), "marker": None, "band": False},
}
REF_NAMES = {"9B": "9B (131k)", "35B": "35B-A3B (256k)", "gpt": "gpt-oss-120b (128k)"}


def ci(xs, n=2000):
    rng = random.Random(0)
    m = sum(xs) / len(xs)
    bs = sorted(sum(xs[rng.randrange(len(xs))] for _ in xs) / len(xs) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def series(rows, recs, arm, kind, n_turns):
    chains = defaultdict(dict)
    for r in rows:
        if r["kind"] == kind:
            chains[(r["grid"], r["chain"])][r["turn"]] = r
    out = []
    for t in range(1, n_turns + 1):
        per = defaultdict(list)
        for (g, _c), tt in chains.items():
            l0, ol = recs[g]["len0"], recs[g]["oracle_len"]
            hist = [tt[i] for i in sorted(tt) if i <= t]
            if arm == "independent":
                b = max([l0] + [h["best_len"] or 0 for h in hist])
            else:
                b = hist[-1]["chain_best_len"]  # a chain that reached the optimum keeps it
            per[g].append((b - l0) / (ol - l0))
        out.append(ci([st.mean(v) for v in per.values()]))
    return out


def reference_rows(index_path, recs):
    out = {}
    for run in json.load(open(index_path))["runs"]:
        lab = next((v for k, v in REF_NAMES.items() if run["name"].startswith(k)), None)
        if lab is None:
            continue
        eps = {}
        for a in run["answers"]:
            eps.setdefault(a["ep"], a)
        by_chain = defaultdict(list)
        for e in eps.values():
            by_chain[(e["grid"], e["chain"])].append(e)
        rows = []
        for (g, c), es in by_chain.items():
            gid = "ref-" + g
            best = recs[gid]["len0"]
            for e in sorted(es, key=lambda e: e["eturn"]):
                if e["end"] == "skipped_at_optimum":
                    continue
                if e["best_len"] is not None and e["best_len"] > best:
                    best = e["best_len"]
                rows.append({"grid": gid, "chain": c, "turn": e["eturn"], "kind": recs[gid]["kind"], "best_len": e["best_len"], "chain_best_len": best})
        out[lab] = rows
    return out


def main():
    out_png, data_path, index_path, *arm_files = sys.argv[1:]
    recs = {}
    for line in open(data_path):
        r = json.loads(line)
        recs[r["id"]] = r
    runs = {}
    for spec in arm_files:
        arm, path = spec.split("=", 1)
        runs[arm] = [json.loads(line) for line in open(path) if line.strip()]
    data = {}
    n_max = 15
    for arm, rows in runs.items():
        n = max(r["turn"] for r in rows)
        n_max = max(n_max, n)
        for kind in KINDS:
            data[(f"4B {arm}", kind)] = series(rows, recs, arm, kind, n)
    for lab, rows in reference_rows(index_path, recs).items():
        for kind in KINDS:
            data[(lab, kind)] = series(rows, recs, "carry", kind, 15)
    json.dump({f"{k[0]}|{k[1]}": v for k, v in data.items()}, open(out_png.rsplit(".", 1)[0] + ".json", "w"), indent=0)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12.5 + (n_max - 15) * 0.25, 5.2), sharey=True, facecolor=SURF)
    for ax, kind in zip(axes, KINDS, strict=True):
        ax.set_facecolor(SURF)
        ends = []
        for name, s in STYLE.items():
            if (name, kind) not in data:
                continue
            v = data[(name, kind)]
            x = list(range(1, len(v) + 1))
            m = [100 * a for a, _, _ in v]
            if s["band"]:
                ax.fill_between(x, [100 * lo for _, lo, _ in v], [100 * hi for _, _, hi in v], color=s["color"], alpha=0.06, lw=0)
            ax.plot(x, m, color=s["color"], lw=s["lw"], ls=s["ls"], marker=s["marker"], ms=4.5 if s["marker"] else 0, label=name, markeredgecolor=SURF, markeredgewidth=1.2, zorder=3 if s["band"] else 2)
            ends.append([m[-1], len(v), name])
        # direct labels at each line's end, nudged apart where ends share an x
        ends.sort()
        for i in range(1, len(ends)):
            if ends[i][1] == ends[i - 1][1] and ends[i][0] - ends[i - 1][0] < 4.2:
                ends[i][0] = ends[i - 1][0] + 4.2
        for yv, xe, name in ends:
            ax.annotate(name, (xe, yv), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)
        n_grids = len({r["grid"] for rows in runs.values() for r in rows if r["kind"] == kind})
        n_chains = len({(r["grid"], r["chain"]) for rows in runs.values() for r in rows if r["kind"] == kind}) // max(1, n_grids)
        ax.set_title(f"{kind.capitalize()} starts ({n_grids} grids x {n_chains} chains)", color=INK, fontsize=11, loc="left", pad=8)
        ax.set_xlim(0.6, n_max + 0.4)
        ax.set_ylim(0, 100)
        ax.set_xticks(list(range(1, n_max + 1, 2 if n_max <= 15 else 3)))
        if n_max > 15:
            ax.axvline(15.5, color="#bdbcb7", lw=0.8, ls=":")
        ax.set_xlabel("Episode (turn)", color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#bdbcb7")
        ax.tick_params(colors=INK2, length=0)
    axes[0].set_ylabel("Gain so far, % of max possible gain", color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0), labelcolor=INK2)
    fig.text(
        0.01,
        0.005,
        "Chain best after each episode; independent = best of the first t independent episodes. max possible gain = optimum length - start length. Bands: 95% bootstrap CI over grids (4B only). Reference models run the carry setting.",
        fontsize=7.8,
        color=INK2,
    )
    fig.subplots_adjust(left=0.06, right=0.88, top=0.85, bottom=0.14, wspace=0.32)
    fig.savefig(out_png, dpi=170, facecolor=SURF)
    print("saved", out_png)


if __name__ == "__main__":
    main()
