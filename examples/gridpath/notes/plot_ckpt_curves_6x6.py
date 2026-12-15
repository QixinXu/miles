import math
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


GRIDPATH_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = Path(os.environ.get("GRIDPATH_BASE_EVAL_DIR", GRIDPATH_DIR / "logs/qwen35_4b_6x6_8x8_t30_1213"))
CONSOLE_LOG = Path(os.environ.get("GRIDPATH_CONSOLE_LOG", GRIDPATH_DIR / "logs/train/gridpath-4b-6x6-32k-absgain-1213.console.log"))
OUT_PATH = Path(os.environ.get("GRIDPATH_PLOT_OUT", GRIDPATH_DIR / "notes/figs/gridpath_6x6_32k_absgain_ckpt_curves.png"))


def parse_base_log(path: Path, arm: str):
    streams = defaultdict(dict)
    opt_map = {}
    grid_map = {}
    pat = re.compile(rf"\[{arm}\] (\S+)_c(\d+)_t(\d+) .*? end (\S+) .*? chain_best (\d+)/(\d+)")
    with path.open() as f:
        for l in f:
            m = pat.search(l)
            if m:
                gid, c, t, end, best, optl = (
                    m.group(1),
                    int(m.group(2)),
                    int(m.group(3)),
                    m.group(4),
                    int(m.group(5)),
                    int(m.group(6)),
                )
                if t <= 8:
                    sid = f"{gid}_c{c:02d}"
                    streams[sid][t] = best
                    opt_map[sid] = optl
                    grid_map[sid] = gid
    return streams, opt_map, grid_map


def parse_online_evals(path: Path):
    with path.open() as f:
        lines = f.readlines()
    hp_idx = [i for i, l in enumerate(lines) if "[gridpath_progress] heldout:" in l]
    blocks = []
    for i in hp_idx:
        if not blocks or i - blocks[-1][-1] > 5000:
            blocks.append([i])
        else:
            blocks[-1].append(i)

    pat = re.compile(r"heldout:(\S+):None#(\d+) ep (\d+)/8 end=(\S+) .*? best=(\d+)/(\d+)")
    evals = []
    for idx, idxs in enumerate(blocks):
        streams = defaultdict(dict)
        opt_map = {}
        grid_map = {}
        for i in idxs:
            m = pat.search(lines[i])
            if m:
                gid, sid, ep, end, best, optl = (
                    m.group(1),
                    int(m.group(2)),
                    int(m.group(3)),
                    m.group(4),
                    int(m.group(5)),
                    int(m.group(6)),
                )
                streams[sid][ep] = best
                opt_map[sid] = optl
                grid_map[sid] = gid
        evals.append((f"iter_{7 + 8 * idx:02d}", streams, opt_map, grid_map))
    return evals


def compute_curve(streams, opt_map, grid_map, kind_filter=None):
    # Returns turns 1..8, mean across grids, SE across grids, AUC
    grid_curves = defaultdict(list)
    for sid, eps in streams.items():
        gid = grid_map[sid]
        if kind_filter == "adv" and "-adv" not in gid:
            continue
        if kind_filter == "con" and "-con" not in gid:
            continue
        optl = opt_map[sid]
        lvls = []
        b = 10
        for t in range(1, 9):
            if t in eps:
                b = max(b, eps[t])
            lvls.append((b - 10) / (optl - 10) if optl > 10 else 1.0)
        grid_curves[gid].append(lvls)

    # Average chains within each grid, then mean & SE across grids
    per_grid = np.array([np.mean(v, axis=0) for v in grid_curves.values()])  # (n_grids, 8)
    mean = per_grid.mean(axis=0)
    se = per_grid.std(axis=0, ddof=1) / math.sqrt(len(per_grid))
    auc = float(mean.mean())
    return np.arange(1, 9), mean, se, auc


def main():
    series = []
    b_carry = parse_base_log(BASE_DIR / "6x6_32k_carry.log", "carry")
    b_mem = parse_base_log(BASE_DIR / "6x6_32k_memory.log", "memory")
    series.append(("Base (carry)", b_carry))
    series.append(("Base (memory)", b_mem))
    for name, st, om, gm in parse_online_evals(CONSOLE_LOG):
        series.append((name, (st, om, gm)))

    styles = {
        "Base (carry)": dict(color="#9aa0a6", ls=":", lw=1.8, marker=".", ms=5, alpha=0.85, zorder=2),
        "Base (memory)": dict(color="#3c4043", ls="--", lw=2.2, marker="o", ms=5.5, alpha=0.95, zorder=4),
        "iter_07": dict(color="#74a9cf", ls="-", lw=1.8, marker="s", ms=5, alpha=0.85, zorder=3),
        "iter_15": dict(color="#fdae6b", ls="-", lw=1.8, marker="^", ms=5.5, alpha=0.85, zorder=3),
        "iter_23": dict(color="#74c476", ls="-", lw=2.0, marker="D", ms=5, alpha=0.90, zorder=4),
        "iter_31": dict(color="#d93025", ls="-", lw=2.8, marker="o", ms=6.5, alpha=1.0, zorder=6),
    }

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)
    panels = [
        (axes[0], None, "Overall (12 grids, 36 chains)"),
        (axes[1], "adv", "Adversarial (6 grids, 18 chains)"),
        (axes[2], "con", "Constructive (6 grids, 18 chains)"),
    ]

    for ax, kfilter, title in panels:
        for name, (st, om, gm) in series:
            ts, mean, se, auc = compute_curve(st, om, gm, kind_filter=kfilter)
            st_kw = styles[name]
            label = f"{name}  (AUC={auc:.3f}, t8={mean[-1]:.3f})"
            ax.plot(ts, mean, label=label, **st_kw)
            if name in ("Base (memory)", "iter_31"):
                ax.fill_between(
                    ts,
                    np.clip(mean - se, 0, 1),
                    np.clip(mean + se, 0, 1),
                    color=st_kw["color"],
                    alpha=0.12 if name == "iter_31" else 0.08,
                    linewidth=0,
                    zorder=1,
                )

            # Direct annotations on overall panel for Base(memory) and iter_31
            if kfilter is None and name == "iter_31":
                for t_idx in [1, 3, 7]:  # t2, t4, t8
                    ax.annotate(
                        f"{mean[t_idx]:.3f}",
                        (ts[t_idx], mean[t_idx]),
                        textcoords="offset points",
                        xytext=(6, 4) if t_idx == 7 else (0, 8),
                        ha="left" if t_idx == 7 else "center",
                        fontsize=8.8,
                        fontweight="bold",
                        color="#d93025",
                    )
            if kfilter is None and name == "Base (memory)":
                for t_idx in [1, 3, 7]:  # t2, t4, t8
                    ax.annotate(
                        f"{mean[t_idx]:.3f}",
                        (ts[t_idx], mean[t_idx]),
                        textcoords="offset points",
                        xytext=(6, -3) if t_idx == 7 else (0, -14),
                        ha="left" if t_idx == 7 else "center",
                        fontsize=8.5,
                        color="#3c4043",
                    )

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Turn (attempt within stream)")
        ax.set_xticks(range(1, 9))
        ax.set_xlim(0.8, 8.75 if kfilter is None else 8.3)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd")

    axes[0].set_ylabel("Mean Normalized Level  (best − 10) / (opt − 10)")
    fig.suptitle(
        "GridPath 6×6 (32K, abs_gain RIME) — Held-Out Scaling Curves Across Checkpoints (±1 SE across grids for Base & iter_31)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
