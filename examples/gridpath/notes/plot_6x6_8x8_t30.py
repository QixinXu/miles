import json
import math
import collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("/data/user_data/qixinx/gridpath_runs/qwen35_4b_6x6_8x8_t30_1213")
out_dir = Path("/home/qixinx/miles/examples/gridpath/notes/figs")
out_dir.mkdir(parents=True, exist_ok=True)


def load_curve(sub, arm, kind_filter=None):
    p = root / sub / f"episodes_{arm}.jsonl"
    by_gct = {(r["grid"], r["chain"], r["turn"]): r for r in (json.loads(l) for l in open(p) if l.strip())}
    by_chain = collections.defaultdict(list)
    for r in by_gct.values():
        if kind_filter and r["kind"] != kind_filter:
            continue
        by_chain[(r["grid"], r["chain"])].append(r)
    for k in by_chain:
        by_chain[k].sort(key=lambda x: x["turn"])
    ts = list(range(1, 31))
    means, ses = [], []
    for t in ts:
        vals = []
        for h in by_chain.values():
            sub_h = [x for x in h if x["turn"] <= t]
            last = sub_h[-1]
            lvl = (last["chain_best_len"] - last["len0"]) / max(1, last["oracle_len"] - last["len0"])
            vals.append(lvl)
        arr = np.array(vals, dtype=float)
        means.append(arr.mean())
        ses.append(arr.std(ddof=1) / math.sqrt(len(arr)))
    return np.array(ts), np.array(means), np.array(ses), len(by_chain)


def place_labels(items, gap=0.052, hi=1.015):
    items = sorted(items, key=lambda x: x[0])
    ys = [x[0] for x in items]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < gap:
            ys[i] = ys[i - 1] + gap
    if ys[-1] > hi:
        shift = ys[-1] - hi
        ys = [y - shift for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            if ys[i + 1] - ys[i] < gap:
                ys[i] = ys[i + 1] - gap
    return [(y, it[1], it[2]) for y, it in zip(ys, items)]


styles = {
    ("32k", "carry"):  dict(color="#2563EB", ls="--", marker="o", ms=3.5, lw=2.0, name="32K carry"),
    ("32k", "memory"): dict(color="#2563EB", ls="-",  marker="s", ms=3.5, lw=2.4, name="32K memory (self)"),
    ("48k", "carry"):  dict(color="#DC2626", ls="--", marker="^", ms=4.0, lw=2.0, name="48K carry"),
    ("48k", "memory"): dict(color="#DC2626", ls="-",  marker="D", ms=3.5, lw=2.4, name="48K memory (self)"),
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11.5,
    "legend.fontsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---- Figure 1: 2-panel (6x6 left, 8x8 right) Overall ----
fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), sharey=True, dpi=180)
for ax, sz, title in [
    (axes[0], "6x6", "6x6 Held-out (12 grids x 3 chains = 36)"),
    (axes[1], "8x8", "8x8 Held-out (12 grids x 3 chains = 36)"),
]:
    ax.axvline(8, color="#6B7280", ls=":", lw=1.2, alpha=0.8)
    ax.text(8.3, 0.03, "t=8 (train turns)", color="#6B7280", fontsize=9, va="bottom")
    finals = []
    for bud in ("32k", "48k"):
        for arm in ("carry", "memory"):
            ts, m, se, n = load_curve(f"{sz}_{bud}", arm)
            st = {k: v for k, v in styles[(bud, arm)].items() if k != "name"}
            nm = styles[(bud, arm)]["name"]
            ax.plot(ts, m, markevery=[0, 3, 7, 11, 14, 19, 24, 29], label=f"{nm}  (t30={m[-1]:.3f})", **st)
            ax.fill_between(ts, np.clip(m - se, 0, 1), np.clip(m + se, 0, 1), color=st["color"], alpha=0.09)
            finals.append((m[-1], st["color"], f"{m[-1]:.3f}"))
    for y, col, txt in place_labels(finals, gap=0.055, hi=1.015):
        ax.text(30.4, y, txt, color=col, fontsize=9.2, fontweight="bold", va="center")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Turn (attempt within stream)")
    ax.set_xlim(1, 33.4)
    ax.set_xticks([1, 4, 8, 12, 15, 20, 25, 30])
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25, ls="-")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94)

axes[0].set_ylabel("Normalized Level  (chain_best - len0) / (opt - len0)")
fig.suptitle("Qwen3.5-4B Offline Eval: 6x6 vs 8x8 Scaling Over 30 Turns (32K & 48K, carry vs memory)", fontsize=14, fontweight="bold", y=0.99)
fig.text(0.5, 0.01, "Scaffold parity with RIME training: v4 WRITE prompt, max_submits=2, no implicit submit, best-so-far carried. Shaded band = +/- 1 SE across 36 chains.", ha="center", fontsize=9.5, color="#4B5563")
fig.tight_layout(rect=[0, 0.04, 1, 0.94])
p1 = out_dir / "gridpath_6x6_8x8_t30_overall.png"
fig.savefig(p1)
plt.close(fig)

# ---- Figure 2: 2x3 (6x6 & 8x8 x Overall / Constructive / Adversarial) ----
fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.2), sharex=True, sharey=True, dpi=180)
cols = [(None, "Overall (n=36)"), ("constructive", "Constructive (n=18)"), ("adversarial", "Adversarial (n=18)")]
for r_idx, sz in enumerate(["6x6", "8x8"]):
    for c_idx, (kf, ctitle) in enumerate(cols):
        ax = axes[r_idx, c_idx]
        ax.axvline(8, color="#6B7280", ls=":", lw=1.1, alpha=0.75)
        finals = []
        for bud in ("32k", "48k"):
            for arm in ("carry", "memory"):
                ts, m, se, n = load_curve(f"{sz}_{bud}", arm, kind_filter=kf)
                st = {k: v for k, v in styles[(bud, arm)].items() if k != "name"}
                nm = styles[(bud, arm)]["name"]
                ax.plot(ts, m, markevery=[0, 3, 7, 11, 14, 19, 24, 29], label=f"{nm} ({m[-1]:.2f})", **st)
                ax.fill_between(ts, np.clip(m - se, 0, 1), np.clip(m + se, 0, 1), color=st["color"], alpha=0.09)
                finals.append((m[-1], st["color"], f"{m[-1]:.2f}"))
        for y, col, txt in place_labels(finals, gap=0.062, hi=1.015):
            ax.text(30.4, y, txt, color=col, fontsize=8.8, fontweight="bold", va="center")
        if r_idx == 0:
            ax.set_title(ctitle, fontweight="bold", pad=8)
        if c_idx == 0:
            ax.set_ylabel(f"{sz}  |  Normalized Level", fontweight="bold")
        if r_idx == 1:
            ax.set_xlabel("Turn")
        ax.set_xlim(1, 33.4)
        ax.set_xticks([1, 4, 8, 12, 15, 20, 25, 30])
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.4)

fig.suptitle("Qwen3.5-4B Offline Eval (30 Turns): 6x6 vs 8x8 Breakdown by Start Kind", fontsize=14.5, fontweight="bold", y=0.99)
fig.text(0.5, 0.01, "Shaded band = +/- 1 SE across chains. Dotted vertical line marks t=8 (RIME training stream length).", ha="center", fontsize=9.5, color="#4B5563")
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
p2 = out_dir / "gridpath_6x6_8x8_t30_by_kind.png"
fig.savefig(p2)
plt.close(fig)
print("SAVED:", p1, p2)
