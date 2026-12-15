"""Build an HTML viewer for gridpath memory chains.

usage:
  python build_memory_viewer.py EPISODES_MEMORY_JSONL TURN_LOGS_JSONL DATA_JSONL OUT_HTML
      [--carry EPISODES_CARRY_JSONL] [--featured-only] [--fragment]

EPISODES_MEMORY_JSONL: offline_eval.py output (arm memory); TURN_LOGS_JSONL: extract_turn_logs.py
output (tool calls without thinking + first reasoning block); DATA_JSONL: the grid dataset.
Per turn the viewer shows the path the turn started from, the submissions, the memory the turn
read and the memory written after it (with the lines it added), and the tool calls.
  --carry          also show, per grid, the carry chains' best lengths on the same grid
  --featured-only  keep only the FEATURED chains (the representative cases)
  --fragment       emit the page body for a Claude artifact (no doctype/head/body; the artifact
                   wraps it) instead of a standalone document
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

# representative chains: constructive climb to the optimum, adversarial climb to the optimum,
# adversarial with the largest escape that never gets longer
FEATURED = [("ref-g25", 0), ("ref-g34", 2), ("ref-g12", 2)]


def load_chains(path):
    chains = defaultdict(list)
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            chains[(r["grid"], r["chain"])].append(r)
    for rows in chains.values():
        rows.sort(key=lambda r: r["turn"])
    return chains


def carry_summary(chains, recs):
    """grid -> [{best, optTurn}] per carry chain."""
    out = defaultdict(list)
    for (g, _c), rows in sorted(chains.items()):
        opt = recs[g]["oracle_len"]
        hit = next((r["turn"] for r in rows if r["chain_best_len"] == opt), None)
        out[g].append({"best": rows[-1]["chain_best_len"], "optTurn": hit, "turns": rows[-1]["turn"]})
    return out


def case_label(tag, ch):
    last = ch["turns"][-1]
    head = f"{tag} · {ch['kind']}："
    if last["chainBest"] == ch["len0"]:
        return head + f"{last['turn']} 轮停在 {ch['len0']}"
    hit = next((t["turn"] for t in ch["turns"] if t["chainBest"] == ch["opt"]), None)
    return head + f"{ch['len0']} → {last['chainBest']}" + (f"，第 {hit} 轮到最优" if hit else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes")
    ap.add_argument("turn_logs")
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--carry")
    ap.add_argument("--featured-only", action="store_true")
    ap.add_argument("--fragment", action="store_true")
    a = ap.parse_args()

    recs = {}
    for line in open(a.data):
        r = json.loads(line)
        recs[r["id"]] = r
    logs = {}
    for line in open(a.turn_logs):
        r = json.loads(line)
        logs[(r["grid"], r["chain"], r["turn"])] = r
    chains = load_chains(a.episodes)
    carry = carry_summary(load_chains(a.carry), recs) if a.carry else {}
    keys = FEATURED if a.featured_only else sorted(chains)

    out_chains = []
    for g, c in keys:
        rows = chains[(g, c)]
        rec = recs[g]
        given = [list(v) for v in rec["start"]]
        turns = []
        for r in rows:
            lg = logs.get((g, c, r["turn"]), {})
            turns.append(
                {
                    "turn": r["turn"],
                    "shown": r["shown_len"],
                    "given": given,
                    "best": r["best_len"],
                    "longer": r["longer"],
                    "end": r["end"],
                    "calls": r["n_calls"],
                    "ctx": r["ctx_tokens"],
                    "subs": [{k: s[k] for k in ("valid", "length", "reason", "where", "implicit")} for s in r["submissions"]],
                    "chainBest": r["chain_best_len"],
                    "chainPath": r["chain_best_path"],
                    "memBefore": r.get("memory_before", ""),
                    "memAfter": r.get("memory_after", ""),
                    "writeFinish": r.get("write_finish"),
                    "writeTokens": r.get("write_tokens"),
                    "actions": lg.get("actions", []),
                    "think": lg.get("first_think") or "",
                }
            )
            given = r["chain_best_path"]
        out_chains.append(
            {
                "grid": g,
                "chain": c,
                "kind": rec["kind"],
                "len0": rec["len0"],
                "opt": rec["oracle_len"],
                "walls": [[i, j] for i, row in enumerate(rec["walls"]) for j, ch in enumerate(row) if ch == "#"],
                "oracle": rec["oracle"],
                "escape": rec.get("escape"),
                "carry": carry.get(g, []),
                "turns": turns,
            }
        )
    if not a.featured_only:
        out_chains.sort(key=lambda x: (x["kind"], int(x["grid"].split("g")[-1]), x["chain"]))
    by_key = {(ch["grid"], ch["chain"]): ch for ch in out_chains}
    featured = [{"grid": g, "chain": c, "label": case_label("ABCDEFGH"[i], by_key[(g, c)])} for i, (g, c) in enumerate(FEATURED) if (g, c) in by_key]
    payload = {"chains": out_chains, "featured": featured}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    top = HEAD + STYLE
    body = BODY.replace("__DATA__", data)
    if a.fragment:
        html = top + body
    else:
        html = '<!doctype html>\n<html lang="zh">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n' + top + "</head>\n<body>\n" + body + "</body>\n</html>\n"
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"wrote {a.out}: {len(out_chains)} chains, {len(html) / 1e6:.1f} MB")


HEAD = """<title>Gridpath Memory Cases</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;600&display=swap">
"""

STYLE = r"""<style>
/* layout: sticky case bar, turn strip, then grid | memory | actions columns that stack on narrow screens */
:root {
  --bg: #f5f5f1; --card: #fcfcfa; --ink: #1b1b1a; --ink2: #52514e; --ink3: #8a8984; --line: #e2e1db;
  --cell: #ecebe5; --soft: #f1f0eb; --rowline: #efeee9; --same-bg: #e9e8e2;
  --path: #2a78d6; --path-bg: #d9e7f8; --add: #1a9e6f; --add-bg: #d4f0e4; --add-ink: #0b6b49;
  --del: #e0612d; --err: #d93f3e; --err-bg: #f9dfde; --err-ink: #9e2626;
  --wall: #3d3c39; --hl: #e39b00; --new-line: #e6f4ec; --accent: #b8132f; --nudge: #8a5a00; --on-strong: #ffffff;
  --sans: "IBM Plex Sans", -apple-system, "Segoe UI", "PingFang SC", "Noto Sans SC", "Microsoft YaHei", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #141413; --card: #1c1c1a; --ink: #ecebe6; --ink2: #b2b0aa; --ink3: #84827c; --line: #33322e;
    --cell: #2a2926; --soft: #22211f; --rowline: #282724; --same-bg: #2e2d2a;
    --path: #5b9ce8; --path-bg: #1d3350; --add: #34c48f; --add-bg: #153b2c; --add-ink: #86e2bd;
    --del: #f0834f; --err: #f06464; --err-bg: #472020; --err-ink: #ffa3a3;
    --wall: #85837c; --hl: #f5b52e; --new-line: #17342a; --accent: #ff6b80; --nudge: #e3b45a; --on-strong: #ffffff;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #141413; --card: #1c1c1a; --ink: #ecebe6; --ink2: #b2b0aa; --ink3: #84827c; --line: #33322e;
  --cell: #2a2926; --soft: #22211f; --rowline: #282724; --same-bg: #2e2d2a;
  --path: #5b9ce8; --path-bg: #1d3350; --add: #34c48f; --add-bg: #153b2c; --add-ink: #86e2bd;
  --del: #f0834f; --err: #f06464; --err-bg: #472020; --err-ink: #ffa3a3;
  --wall: #85837c; --hl: #f5b52e; --new-line: #17342a; --accent: #ff6b80; --nudge: #e3b45a; --on-strong: #ffffff;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.55 var(--sans); }
body::before { content: ""; position: fixed; inset: 0 0 auto; height: env(safe-area-inset-top, 0px); z-index: 10; background: var(--card); }
.gutter { padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
header { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 5; background: var(--card); border-bottom: 1px solid var(--line); padding-block: 10px; display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center; }
header h1 { font-size: 16px; margin: 0; font-weight: 600; letter-spacing: 0.01em; }
@media (max-width: 780px) { header { position: static; } }
select { font: inherit; padding: 4px 8px; border: 1px solid var(--line); border-radius: 6px; background: var(--card); color: var(--ink); max-width: 100%; }
.feat { display: flex; gap: 8px; flex-wrap: wrap; }
.feat button { font: inherit; font-size: 13px; border: 1px solid var(--line); background: var(--card); border-radius: 999px; padding: 3px 12px; cursor: pointer; color: var(--ink2); }
.feat button:hover { border-color: var(--ink3); }
.feat button.on { border-color: var(--accent); color: var(--accent); }
button:focus-visible, select:focus-visible, .chip:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
main { padding-block: 14px 40px; max-width: 1680px; margin: 0 auto; }
.summary { color: var(--ink2); margin: 2px 0 4px; max-width: 110ch; }
.carry { color: var(--ink2); margin: 0 0 10px; font-size: 13px; }
.carry b { color: var(--ink); font-variant-numeric: tabular-nums; }
.timeline { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 14px; }
.chip { min-width: 52px; border: 1px solid var(--line); background: var(--card); border-radius: 8px; padding: 4px 6px; text-align: center; cursor: pointer; user-select: none; }
.chip .t { font-size: 11px; color: var(--ink3); }
.chip .v { font-weight: 600; font-variant-numeric: tabular-nums; font-family: var(--mono); }
.chip.up { border-color: var(--add); background: var(--add-bg); }
.chip.opt .v::after { content: " ★"; color: var(--add); }
.chip.trunc .t::after { content: " ✂"; }
.chip.sel { outline: 2px solid var(--accent); outline-offset: 1px; }
.cols { display: grid; grid-template-columns: minmax(340px, 400px) minmax(0, 1fr) minmax(0, 0.9fr); gap: 14px; align-items: start; }
@media (max-width: 1250px) { .cols { grid-template-columns: minmax(320px, 400px) minmax(0, 1fr); } .col3 { grid-column: 1 / -1; } }
@media (max-width: 780px) { .cols { grid-template-columns: minmax(0, 1fr); } }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; min-width: 0; }
.card h2 { font-size: 14px; margin: 0 0 8px; font-weight: 600; }
.card h2 small { font-weight: 400; color: var(--ink2); margin-left: 6px; }
.grid { display: grid; grid-template-columns: 22px repeat(10, minmax(0, 1fr)); gap: 2px; max-width: 370px; }
.grid .lab { font-size: 11px; color: var(--ink3); display: flex; align-items: center; justify-content: center; font-family: var(--mono); }
.cell { aspect-ratio: 1; border-radius: 4px; background: var(--cell); position: relative; display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 13px; }
.cell.wall { background: var(--wall); }
.cell.path { background: var(--path-bg); }
.cell.path::before { content: ""; width: 42%; height: 42%; border-radius: 50%; background: var(--path); }
.cell.sg { background: var(--path); color: var(--on-strong); }
.cell.add { background: var(--add-bg); }
.cell.add::before { content: "+"; color: var(--add); font-size: 16px; }
.cell.del { box-shadow: inset 0 0 0 2px var(--del); }
.cell.del::after { content: ""; position: absolute; left: 18%; right: 18%; top: 50%; height: 2px; background: var(--del); transform: rotate(-45deg); }
.cell .err { position: absolute; top: -5px; right: -5px; background: var(--err); color: var(--on-strong); font-size: 10px; line-height: 15px; min-width: 15px; height: 15px; border-radius: 8px; padding: 0 3px; z-index: 2; }
.cell.err-cell { box-shadow: inset 0 0 0 2px var(--err); }
.cell .opt { position: absolute; width: 22%; height: 22%; border-radius: 50%; border: 2px solid var(--ink); bottom: 8%; left: 8%; }
.cell.hl { outline: 3px solid var(--hl); outline-offset: 1px; z-index: 3; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--ink2); margin: 10px 0 6px; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -2px; margin-right: 4px; }
.sw-path { background: var(--path); } .sw-add { background: var(--add-bg); box-shadow: inset 0 0 0 2px var(--add); }
.sw-del { box-shadow: inset 0 0 0 2px var(--del); } .sw-err { background: var(--err); } .sw-wall { background: var(--wall); }
label.tog { font-size: 13px; color: var(--ink2); display: inline-flex; gap: 6px; align-items: center; cursor: pointer; }
.subs { margin: 10px 0 0; padding: 0; list-style: none; }
.subs li { padding: 3px 0; border-top: 1px dashed var(--line); font-size: 13px; }
.subs li:first-child { border-top: 0; }
.badge { display: inline-block; font-size: 11px; padding: 0 6px; border-radius: 4px; margin-right: 6px; font-weight: 600; }
.b-ok { background: var(--add-bg); color: var(--add-ink); }
.b-same { background: var(--same-bg); color: var(--ink2); }
.b-bad { background: var(--err-bg); color: var(--err-ink); }
.meta { font-size: 12px; color: var(--ink2); margin-top: 8px; }
.tabs { display: flex; gap: 4px; margin-bottom: 8px; flex-wrap: wrap; }
.tabs button { font: inherit; font-size: 13px; border: 1px solid var(--line); background: var(--card); border-radius: 6px; padding: 3px 10px; cursor: pointer; color: var(--ink2); }
.tabs button.on { background: var(--ink); color: var(--bg); border-color: var(--ink); }
.mem { font-size: 13px; }
.mem h4 { font-size: 13px; margin: 10px 0 4px; color: var(--ink); }
.mem .ln { padding: 1px 6px; border-left: 3px solid transparent; white-space: pre-wrap; overflow-wrap: anywhere; }
.mem .ln.new { background: var(--new-line); border-left-color: var(--add); }
.mem .ln.bul { padding-left: 18px; text-indent: -10px; }
.mem code, .act code { background: var(--cell); padding: 0 3px; border-radius: 3px; font-size: 12px; font-family: var(--mono); }
.co { border-bottom: 1px dotted var(--ink3); cursor: help; }
.co.wrong { color: var(--err-ink); border-bottom: 1px solid var(--err); }
details { margin-top: 8px; }
details summary { cursor: pointer; color: var(--ink2); font-size: 13px; }
.removed .ln { color: var(--ink3); text-decoration: line-through; }
.act { max-height: 70vh; overflow: auto; font-size: 12.5px; }
.act .row { display: grid; grid-template-columns: 30px minmax(0, 1fr); gap: 6px; padding: 3px 0; border-top: 1px solid var(--rowline); }
.act .n { color: var(--ink3); text-align: right; font-variant-numeric: tabular-nums; }
.act .fn { font-weight: 600; font-family: var(--mono); }
.act .res { color: var(--ink2); white-space: pre-wrap; overflow-wrap: anywhere; font-family: var(--mono); font-size: 11.5px; }
.act .sub .fn { color: var(--accent); }
.act .nudge { color: var(--nudge); }
.think { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; color: var(--ink2); max-height: 40vh; overflow: auto; background: var(--soft); padding: 8px; border-radius: 6px; }
.note { font-size: 12px; color: var(--ink3); }
#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--bg); font-size: 12px; padding: 3px 8px; border-radius: 5px; z-index: 20; }
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; } }
</style>
"""

BODY = r"""<header class="gutter">
  <h1>gridpath · memory 案例</h1>
  <div class="feat" id="feat"></div>
  <select id="sel" aria-label="选择链"></select>
  <span class="note">← → 切换轮次</span>
</header>
<main class="gutter">
  <div class="summary" id="summary"></div>
  <div class="carry" id="carry" hidden></div>
  <div class="timeline" id="timeline"></div>
  <div class="cols">
    <div class="card col1">
      <h2 id="gridTitle"></h2>
      <div class="grid" id="grid"></div>
      <div class="legend">
        <span><i class="sw-path"></i>路径</span>
        <span><i class="sw-add"></i>本轮新路径新增</span>
        <span><i class="sw-del"></i>本轮新路径去掉</span>
        <span><i class="sw-err"></i>无效提交出错的格子</span>
        <span><i class="sw-wall"></i>墙</span>
      </div>
      <label class="tog"><input type="checkbox" id="optTog"> 显示一条最长路径（○）</label>
      <ul class="subs" id="subs"></ul>
      <div class="meta" id="meta"></div>
    </div>
    <div class="card col2">
      <h2>Memory <small id="memNote"></small></h2>
      <div class="tabs" id="memTabs">
        <button data-k="after" class="on">本轮结束后写的</button>
        <button data-k="before">本轮开始时读到的</button>
      </div>
      <label class="tog" style="margin-bottom:6px"><input type="checkbox" id="wallTog"> 标出说成墙但实际不是墙的坐标</label>
      <div class="mem" id="mem"></div>
      <details class="removed" id="removedBox"><summary id="removedSum"></summary><div class="mem" id="removed"></div></details>
    </div>
    <div class="card col3">
      <h2 id="actTitle"></h2>
      <details><summary>第一段推理（截断到 2500 字符）</summary><div class="think" id="think"></div></details>
      <div class="act" id="act" style="margin-top:8px"></div>
    </div>
  </div>
</main>
<div id="tip" hidden></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const REASON = {touches: 'touches（某格邻居超过 2 个）', dead_end: 'dead end（某格邻居不足 2 个）', extra_pieces: 'extra pieces（有不连通的格子）', end_degree: 'S/G 的邻居数不对'};
const ENDS = {submits_used: '4 次提交用完', budget: '64k 预算用完', call_limit: '工具调用到上限', stopped: '模型停下', optimum: '提交了最优长度'};
let C = null, T = 0, memTab = 'after';
const $ = id => document.getElementById(id);
const key = (r, c) => r + ',' + c;
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function chainLabel(ch) {
  const last = ch.turns[ch.turns.length - 1];
  return `${ch.grid} · ${ch.kind} · 第${ch.chain + 1}条链 · ${ch.len0} → ${last.chainBest}（最优 ${ch.opt}）`;
}
function initSelect() {
  const sel = $('sel');
  for (const kind of ['adversarial', 'constructive']) {
    const og = document.createElement('optgroup'); og.label = kind;
    D.chains.forEach((ch, i) => { if (ch.kind === kind) { const o = document.createElement('option'); o.value = i; o.textContent = chainLabel(ch); og.appendChild(o); } });
    sel.appendChild(og);
  }
  sel.onchange = () => pick(+sel.value, 0);
  sel.hidden = D.chains.length <= D.featured.length;
  const feat = $('feat');
  D.featured.forEach(f => {
    const i = D.chains.findIndex(ch => ch.grid === f.grid && ch.chain === f.chain);
    if (i < 0) return;
    const b = document.createElement('button'); b.textContent = f.label; b.dataset.i = i;
    b.onclick = () => pick(i, 0); feat.appendChild(b);
  });
}
function setHash(t) { try { history.replaceState(null, '', '#' + C.grid + '-c' + C.chain + '-t' + t); } catch (e) {} }
function pick(i, t) {
  C = D.chains[i]; $('sel').value = i;
  document.querySelectorAll('#feat button').forEach(b => b.classList.toggle('on', +b.dataset.i === i));
  $('summary').innerHTML = `${esc(C.grid)}（${C.kind}）第 ${C.chain + 1} 条 memory 链：起点长度 <b>${C.len0}</b>，最优 <b>${C.opt}</b>` +
    (C.escape != null ? `，起点至少要丢掉 ${C.escape} 个格子才可能变长` : '') +
    `。下面每个方块是一轮，数字是这一轮结束后本链的最好长度；绿色 = 这一轮变长了，★ = 到了最优，✂ = 这一轮 WRITE 被截断、沿用了旧 memory。`;
  const cb = $('carry');
  if (C.carry && C.carry.length) {
    cb.hidden = false;
    cb.innerHTML = `同一道题 carry 的 ${C.carry.length} 条链：最好长度 ` + C.carry.map(x => `<b>${x.best}</b>` + (x.optTurn ? `（第 ${x.optTurn} 轮到最优）` : `（${x.turns} 轮）`)).join(' / ');
  } else cb.hidden = true;
  const tl = $('timeline'); tl.innerHTML = '';
  C.turns.forEach((tt, j) => {
    const d = document.createElement('div');
    d.className = 'chip' + (tt.longer ? ' up' : '') + (tt.longer && tt.chainBest === C.opt ? ' opt' : '') + (tt.writeFinish && tt.writeFinish !== 'stop' ? ' trunc' : '');
    d.tabIndex = 0; d.setAttribute('role', 'button');
    d.innerHTML = `<div class="t">第 ${tt.turn} 轮</div><div class="v">${tt.chainBest}</div>`;
    d.onclick = () => showTurn(j);
    d.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); showTurn(j); } };
    tl.appendChild(d);
  });
  showTurn(t);
}
function cellsOf(list) { return new Set(list.map(v => key(v[0], v[1]))); }

function showTurn(j) {
  T = Math.max(0, Math.min(C.turns.length - 1, j));
  const tt = C.turns[T];
  document.querySelectorAll('.chip').forEach((d, k) => d.classList.toggle('sel', k === T));
  setHash(tt.turn);
  drawGrid(tt);
  drawSubs(tt);
  drawMem(tt);
  drawActs(tt);
}
function drawGrid(tt) {
  const walls = cellsOf(C.walls), given = cellsOf(tt.given), oracle = cellsOf(C.oracle);
  const improved = tt.longer;
  const nb = improved ? cellsOf(tt.chainPath) : null;
  const errs = {};
  let n = 0;
  tt.subs.forEach(s => { if (s.implicit) return; n += 1; if (!s.valid && s.where) { const k = key(s.where[0], s.where[1]); (errs[k] = errs[k] || []).push(n); } });
  $('gridTitle').innerHTML = `第 ${tt.turn} 轮开始时的路径 <small>长度 ${tt.shown}` + (improved ? `，本轮变成 ${tt.best}` : '') + `</small>`;
  const g = $('grid'); g.innerHTML = '<div></div>';
  for (let c = 1; c <= 10; c++) g.insertAdjacentHTML('beforeend', `<div class="lab">${c}</div>`);
  const showOpt = $('optTog').checked;
  for (let r = 0; r < 10; r++) {
    g.insertAdjacentHTML('beforeend', `<div class="lab">${r + 1}</div>`);
    for (let c = 0; c < 10; c++) {
      const k = key(r, c), d = document.createElement('div');
      d.className = 'cell'; d.dataset.k = (r + 1) + ',' + (c + 1);
      const isS = r === 9 && c === 0, isG = r === 0 && c === 9;
      if (walls.has(k)) d.classList.add('wall');
      else if (isS || isG) { d.classList.add('sg'); d.textContent = isS ? 'S' : 'G'; }
      else if (improved && nb.has(k) && !given.has(k)) d.classList.add('add');
      else if (given.has(k)) { d.classList.add('path'); if (improved && !nb.has(k)) d.classList.add('del'); }
      if (errs[k]) { d.classList.add('err-cell'); d.insertAdjacentHTML('beforeend', `<span class="err">${errs[k].join(',')}</span>`); }
      if (showOpt && oracle.has(k) && !isS && !isG) d.insertAdjacentHTML('beforeend', '<span class="opt"></span>');
      d.title = `(${r + 1},${c + 1})`;
      g.appendChild(d);
    }
  }
}
function drawSubs(tt) {
  const ul = $('subs'); ul.innerHTML = '';
  let n = 0;
  tt.subs.forEach(s => {
    const li = document.createElement('li');
    const tag = s.implicit ? '自动提交' : `第 ${++n} 次提交`;
    if (s.valid) {
      const up = s.length > tt.shown;
      li.innerHTML = `<span class="badge ${up ? 'b-ok' : 'b-same'}">${up ? '变长' : '没变长'}</span>${tag}：有效，长度 ${s.length}`;
    } else {
      const w = s.where ? `，位置 (${s.where[0] + 1},${s.where[1] + 1})` : '';
      li.innerHTML = `<span class="badge b-bad">无效</span>${tag}：${esc(REASON[s.reason] || s.reason)}${w}`;
    }
    ul.appendChild(li);
  });
  if (!tt.subs.length) ul.innerHTML = '<li>没有提交</li>';
  $('meta').textContent = `结束原因：${ENDS[tt.end] || tt.end} · 工具调用 ${tt.calls} 次 · 上下文 ${(tt.ctx / 1000).toFixed(1)}k token · WRITE ${tt.writeTokens ?? '-'} token` + (tt.writeFinish && tt.writeFinish !== 'stop' ? '（被截断，沿用旧 memory）' : '');
}
function isWallLine(s) { const l = s.toLowerCase(); return (l.includes('wall') || l.includes('#')) && !/not a wall|no wall|free|open|adjacent|next to|near|around|beside|avoid/.test(l); }
function fmtLine(raw, wallsSet, markWrong) {
  let s = esc(raw).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '<code>$1</code>');
  const wl = markWrong && isWallLine(raw);
  s = s.replace(/\((\d{1,2})\s*,\s*(\d{1,2})\)/g, (m, a, b) => {
    a = +a; b = +b;
    if (a < 1 || a > 10 || b < 1 || b > 10) return m;
    const isSG = (a === 10 && b === 1) || (a === 1 && b === 10);
    const wrong = wl && !isSG && !wallsSet.has(key(a - 1, b - 1));
    return `<span class="co${wrong ? ' wrong' : ''}" data-k="${a},${b}">${m}</span>`;
  });
  return s;
}
function renderMem(text, prevSet, wallsSet, markWrong) {
  const out = [];
  for (const raw of text.split('\n')) {
    const t = raw.trim();
    if (!t) continue;
    const isNew = prevSet && !prevSet.has(t);
    if (/^#{1,6}\s/.test(t)) { out.push(`<h4 class="ln${isNew ? ' new' : ''}">${fmtLine(t.replace(/^#+\s*/, ''), wallsSet, markWrong)}</h4>`); continue; }
    const bul = /^([-*]|\d+\.)\s+/.test(t);
    const indent = raw.match(/^\s*/)[0].length;
    out.push(`<div class="ln${bul ? ' bul' : ''}${isNew ? ' new' : ''}" style="margin-left:${Math.min(indent, 12) * 4}px">${fmtLine(bul ? '• ' + t.replace(/^([-*]|\d+\.)\s+/, '') : t, wallsSet, markWrong)}</div>`);
  }
  return out.join('') || '<div class="ln" style="color:var(--ink3)">（空：第 1 轮开始时还没有 memory）</div>';
}
function drawMem(tt) {
  const wallsSet = cellsOf(C.walls), markWrong = $('wallTog').checked;
  const before = tt.memBefore || '', after = tt.memAfter || '';
  const bset = new Set(before.split('\n').map(s => s.trim()).filter(Boolean));
  const aset = new Set(after.split('\n').map(s => s.trim()).filter(Boolean));
  if (memTab === 'after') {
    $('memNote').textContent = `第 ${tt.turn} 轮结束后写的，第 ${tt.turn + 1} 轮会读到 · 绿色 = 本轮新写的行 · ${after.length} 字符`;
    $('mem').innerHTML = renderMem(after, bset.size ? bset : null, wallsSet, markWrong);
    const removed = before.split('\n').filter(s => s.trim() && !aset.has(s.trim()));
    $('removedBox').hidden = !removed.length;
    $('removedSum').textContent = `本轮删掉或改写的旧行（${removed.length}）`;
    $('removed').innerHTML = renderMem(removed.join('\n'), null, wallsSet, markWrong);
  } else {
    $('memNote').textContent = `第 ${tt.turn} 轮开始时 ACT 读到的（= 上一轮写的）· ${before.length} 字符`;
    $('mem').innerHTML = renderMem(before, null, wallsSet, markWrong);
    $('removedBox').hidden = true;
  }
}
function drawActs(tt) {
  $('actTitle').innerHTML = `第 ${tt.turn} 轮的操作 <small>${tt.actions.length} 条（不含思考）</small>`;
  $('think').textContent = tt.think || '（无）';
  const box = $('act'); box.innerHTML = '';
  const subs = tt.subs.filter(s => !s.implicit);
  let si = 0;
  tt.actions.forEach((a, i) => {
    const [fn, args, res] = a;
    const d = document.createElement('div');
    let r = res;
    if (fn === 'submit') {
      const s = subs[si++];
      if (r == null && s) r = s.valid ? `a valid path of length ${s.length}（本轮结束）` : `invalid: ${s.reason}（本轮结束）`;
    }
    if (fn === '(nudge)') { d.className = 'row nudge'; d.innerHTML = `<div class="n">·</div><div>提醒：${esc(r || '')}</div>`; box.appendChild(d); return; }
    d.className = 'row' + (fn === 'submit' ? ' sub' : '');
    const m = /row=(\d+), col=(\d+)/.exec(args || '');
    const argHtml = m ? `<span class="co" data-k="${m[1]},${m[2]}">(${m[1]},${m[2]})</span>` : esc(args || '');
    d.innerHTML = `<div class="n">${i + 1}</div><div><span class="fn">${esc(fn)}</span>${args || fn === 'submit' ? ' ' + argHtml : ''}<div class="res">${esc(r == null ? '' : r)}</div></div>`;
    box.appendChild(d);
  });
}
// hover a coordinate -> highlight the cell, tooltip with the true cell content
document.addEventListener('mouseover', e => {
  const co = e.target.closest('.co'); const tip = $('tip');
  document.querySelectorAll('.cell.hl').forEach(x => x.classList.remove('hl'));
  if (!co) { tip.hidden = true; return; }
  const cell = document.querySelector(`.cell[data-k="${co.dataset.k}"]`);
  if (cell) {
    cell.classList.add('hl');
    const [r, c] = co.dataset.k.split(',').map(Number);
    const walls = cellsOf(C.walls), given = cellsOf(C.turns[T].given);
    const k = key(r - 1, c - 1);
    const what = walls.has(k) ? '墙 #' : (r === 10 && c === 1) ? 'S' : (r === 1 && c === 10) ? 'G' : given.has(k) ? '本轮开始时在路径上 *' : '空格 .';
    tip.textContent = `(${r},${c})：${what}`; tip.hidden = false;
  }
});
document.addEventListener('mousemove', e => { const tip = $('tip'); tip.style.left = (e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; });
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowRight') showTurn(T + 1);
  if (e.key === 'ArrowLeft') showTurn(T - 1);
});
$('memTabs').onclick = e => { const b = e.target.closest('button'); if (!b) return; memTab = b.dataset.k; document.querySelectorAll('#memTabs button').forEach(x => x.classList.toggle('on', x === b)); drawMem(C.turns[T]); };
$('optTog').onchange = () => drawGrid(C.turns[T]);
$('wallTog').onchange = () => drawMem(C.turns[T]);
initSelect();
(function start() {
  const m = /^#(.+)-c(\d+)-t(\d+)$/.exec(location.hash || '');
  if (m) { const i = D.chains.findIndex(ch => ch.grid === m[1] && ch.chain === +m[2]); if (i >= 0) return pick(i, +m[3] - 1); }
  const f = D.featured[0]; const i = f ? D.chains.findIndex(ch => ch.grid === f.grid && ch.chain === f.chain) : 0;
  pick(i >= 0 ? i : 0, 0);
})();
</script>
"""

if __name__ == "__main__":
    main()
