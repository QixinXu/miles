"""Build standalone interactive HTML Case Study & Trajectory Viewer for 6x6 + 32K RIME held-out evals."""
import base64
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

GRIDPATH_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("GRIDPATH_EVAL_DATA_ROOT", GRIDPATH_DIR / "logs/heldout_eval_data"))
OUT_HTML = Path(os.environ.get("GRIDPATH_VIEWER_OUT", GRIDPATH_DIR / "notes/heldout_6x6_32k_viewer.html"))

CALL_RE = re.compile(r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", re.S)
RESP_RE = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.S)
THINK_RE = re.compile(r"<think>\n?(.*?)(</think>|$)", re.S)
TOG_RE = re.compile(r"\(row (\d+), column (\d+)\) is now ([*.])")
MEM_REF_RE = re.compile(
    r"\b(memory|notes?|previous attempt|earlier attempt|last attempt|prior attempt|recorded|lessons?|grid facts|next steps|from before)\b",
    re.I,
)

FEATURED_CASES = [
    {
        "id": "cs_00005_con_t2_surgical",
        "title": "9次调用外科手术破局：Memory 精准指路 Col-4 扩环",
        "category": "成功突破",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00005-con",
        "chain_idx": 29,
        "compare_with": ["eval_15", 29],
        "highlight_turns": [1, 2],
        "summary_zh": (
            "t1 中 ACT 拆掉 (5,2) 经由 Col-3 绕行拿到 12 步，随后尝试左扩 Col-1 撞上起点双邻居冲突后稳妥回退保底；"
            "WRITE 精准沉淀了「侧道扩环（Side-Lane Detour）」模式并在 Next steps 明确指出向 Col-4/5 进一步扩展。"
            "t2 中 ACT 直接承接该记忆，全轮仅用 9 次工具调用（ctx=7,822 tokens），用 4 次外科手术式 toggle 清除 (5,3) 并把绕行弧推至 (6,4)-(5,4)-(4,4)，"
            "首次 submit 即一击锁定 14/14 最优解（AUC=0.938，对比 eval_15 同链前 3 轮连续零提交截断、t4 才解出且 AUC 仅 0.625）。"
            "（同时注意：即便在这条成功链里，t1 WRITE 也把实际是墙的 (3,3) 误写成了 free，勾选「坐标幻觉标红」即可一眼看到。）"
        ),
    },
    {
        "id": "cs_00002_adv_escape",
        "title": "跨 ckpt 最大逆袭：两轮破除 escape=4 对抗陷阱",
        "category": "成功突破",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00002-adv",
        "chain_idx": 12,
        "compare_with": ["eval_23", 12],
        "highlight_turns": [1, 2],
        "summary_zh": (
            "00002-adv 是 eval_31 相比 eval_7 进步最大的题目（ΔAUC=+0.417，从 0.417 升至 0.833）。"
            "本链 t1 中 ACT 果断舍弃原路径的 Row-4 陷阱，开辟底部 U 形环 (5,3)-(6,3)-(6,4)-(6,5)-(5,5)-(4,5) 拿到 12 步，随后试探右上角时触发 G 双邻居冲突；"
            "WRITE 明确保留底部环作为长度缓冲，并标注 G 邻居 (1,5)/(2,6) 互斥规则。"
            "t2 中 ACT 保住底部环、果断清掉 (2,6)/(3,6) 改走 (3,5)-(3,4)-(2,4)-(1,4)-(1,5)-G，首次 submit 被残留孤点 (3,2) 拦截后立刻单步清理，二次 submit 达成 14/14 最优（AUC=0.938）；"
            "反观 eval_23 同链 c12 因 Writer 在 t1 误把 (4,2)-(4,4) 写死为「必经之桥」，导致全 8 轮零提交且全部预算截断（AUC=0.000）。"
        ),
    },
    {
        "id": "cs_00000_adv_18step_t3",
        "title": "最难 18 步对抗图 t3 登顶：双提交 16→18 极限压榨",
        "category": "成功突破",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00000-adv",
        "chain_idx": 1,
        "compare_with": ["eval_7", 1],
        "highlight_turns": [1, 2, 3],
        "summary_zh": (
            "00000-adv 是最优长达 18 步的高难对抗图，eval_7 三链无一解出（c1 仅 12/18, AUC=0.094）。"
            "本链 t1 逃出原左上陷阱并发现底部回折环（12 步）；t2 试图把底部环向 Col-5/6 延伸时反复在 (5,5) 撞上 T 型分叉并预算截断，"
            "WRITE 随即把 (5,5) 诊断为「薄连接节点」并建议改由 (4,3) 切入。"
            "t3 迎来转折：ACT 融合上中段与底部环，精准清掉 (6,6)/(5,6) 解除 (5,5) 分叉后在首次 submit 拿下 16 步；"
            "随后利用剩余 1 次 submit 与充裕上下文（ctx=16,610），仅用 4 次 toggle 拆掉 (3,2) 并在 Row-2 弹出 (2,1)-(2,2)-(2,3) 小回环，二次 submit 直接封顶 18/18（AUC=0.812）。"
        ),
    },
    {
        "id": "cs_00005_adv_memory_rescue",
        "title": "Memory 抢救「未提交的最优解」：从截断贪心到 t3 秒杀",
        "category": "成功突破",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00005-adv",
        "chain_idx": 25,
        "compare_with": ["eval_15", 25],
        "highlight_turns": [1, 2, 3],
        "summary_zh": (
            "本链揭示了 RIME 中极具启发性的「零提交截断 + Memory 跨轮抢救」现象。"
            "t1 中 ACT 实际上在最后一步已经构造出合法的 14 步最优路径（getPath 确认 14 步），却在调用 submit() 前瞬间耗尽 32K 预算，导致该轮记 0 分；"
            "但 WRITE 完整记录了这条未提交的 14 步底部绕行方案。t2 中 ACT 照着记忆仅用十余步就重现了 14 步路径，却因贪心听信记忆建议去试探 (3,6) 而把路径改坏、再次零提交截断；"
            "WRITE 迅速纠偏，标出 (3,6) 为死胡同并明确指令「验证连通后立即提交保存 14 步」。t3 中 ACT 按图索骥重建 14 步并果断提交，仅 26 次调用（ctx=10,355）即拿下 14/14（对比 eval_15 c25 拖到 t6 才解出、AUC 0.375）。"
        ),
    },
    {
        "id": "cs_00004_con_staircase",
        "title": "教科书式三阶梯爬坡：10→12→14→16 逐段拼接结构",
        "category": "渐进爬坡",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00004-con",
        "chain_idx": 22,
        "compare_with": ["eval_31", 21],
        "highlight_turns": [1, 2, 4, 5],
        "summary_zh": (
            "本链完整呈现了多轮渐进式结构积累（10→12→14→16）：t1 确立左边界 Col-1 + Row-2 骨干路线（12 步），WRITE 总结出外围包抄策略；"
            "t2 保留该骨干并在中右段插入 Row-3 的 S 形绕行 (2,4)-(3,4)-(3,5)-(3,6)-(2,6)-G 推进至 14 步，WRITE 同步提示可继续利用 Row-1。"
            "t3–t4 尝试接入 Row-1 时连续在 (2,5) 触发度-3 汇合冲突导致预算耗尽，WRITE 在 t4 精准定位 (2,5) 瓶颈并要求显式保持 (2,5) 为空。"
            "t5 中 ACT 完好保留前两阶段成果，仅用 17 次调用（ctx=8,558）、6 次精准 toggle 将 (2,2)-(2,3) 替换为 Row-1 镜像 U 形环，首提即达 16/16（对比同 ckpt 兄弟链 c21 卡死在 12 步、后 6 轮零突破）。"
        ),
    },
    {
        "id": "cs_00004_adv_regression_c18",
        "title": "00004-adv 退步解剖：右翼局部执念、连跪截断与记忆膨胀",
        "category": "退步剖析",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00004-adv",
        "chain_idx": 18,
        "compare_with": ["eval_7", 19],
        "highlight_turns": [1, 2, 7, 8],
        "summary_zh": (
            "syn6h_s301-00004-adv 是 eval_31 退步最剧烈的题目（AUC 从 eval_7 的 0.681 跌至 0.111，且 eval_23 已跌至 0.083）。"
            "本链 c18 暴露了典型「局部微调陷阱」：t1–t7 全部耗尽 32K 预算，其中 t2–t7 连续 6 轮 submits=0，ACT 执着于保留 S->(5,1) 并反复微调右翼 (2,5)/(3,5)/(4,5)/(4,6)（单轮调用高达 145 次），反复撞上 G 与 (3,5) 度数冲突；"
            "WRITE 未能跳出局部视角，反而不断叠加细碎坐标防御条款，使记忆从 1,872 字符膨胀至 t7 的 5,019 字符。"
            "直到 t8 才终于发现 14 步左上绕行，但已无轮次去解锁 +2 起点钩子 S->(6,2)->(5,2)->(4,2)->(4,1)；对比 eval_7 c19 在 t2 即重构左列拿 14 步、t3 补齐起点钩子 16/16 完胜。"
        ),
    },
    {
        "id": "cs_00006_adv_chronic_truncation",
        "title": "8 轮全预算截断：右下死胡同诱饵与「保脊柱」误区",
        "category": "顽固截断",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00006-adv",
        "chain_idx": 31,
        "compare_with": ["eval_31", 32],
        "highlight_turns": [1, 2, 7, 8],
        "summary_zh": (
            "00006-adv（escape=4）是全集最顽固的难题之一，本链 c31 创下 8/8 end=budget、6/8 submits=0、AUC=0.000 的全面卡壳记录。"
            "深度拆解可见双重死结：一是网格右下角 3×3 自由区看似空旷，实则被 (2,5),(2,6),(3,6),(4,4),(5,4) 墙体封死成单入口死胡同，ACT 直到 t7–t8 仍在反复探测该区域白耗预算；"
            "二是 WRITE 从 t1 起就写入「维持 Col-1 主脊柱」与「保留 (2,3) 桥接」的保守原则，导致 ACT 每次在左侧/顶部加环都在 (3,1)/(2,1)/(1,3)/(3,3) 撞上度-3 死锁。"
            "同 ckpt 兄弟链 c32 提供了完美对照：c32 的 Writer 在 t2 精准悟出「必须切断 (4,1) 才能安全嫁接侧环」，t3 首步 toggle(4,1) 立即破局拿下 14/14 最优。"
        ),
    },
    {
        "id": "cs_00004_adv_memory_poison_c19",
        "title": "一条幻觉毒化 6 轮：Writer 虚构墙体阻断，锁死全部最优通道",
        "category": "Memory 误导",
        "eval_step": "eval_31",
        "grid_id": "syn6h_s301-00004-adv",
        "chain_idx": 19,
        "compare_with": ["eval_7", 19],
        "highlight_turns": [3, 5, 7, 8],
        "summary_zh": (
            "本链是 00004-adv 在 eval_31 归零（AUC=0.000, final=10/16）的另一关键病灶，也是最典型的 Memory 幻觉毒化反例。"
            "t3 结束时，Writer 在 Grid Facts 中凭空捏造了一条违背棋盘事实的硬约束——声称「(3,2) 墙体阻断了经过 (2,1) 的纵向通路，迫使 Row-2 必须经 (2,2) 才能到 Row-1」（实际上 (4,1)->(3,1)->(2,1)->(1,1) 全线畅通），该错误记忆随后一字不差地复制延续了 t3→t8 整整 6 轮；"
            "t5 又叠加了第二条错误判断，断言「经 (6,2)->(5,2) 绕行无法增加长度」。"
            "这两条幻觉精准封禁了 16 步最优解所需的两大核心构件（左列上行与起点钩子），导致 ACT 后半程被迫在错误的中间/右翼区域不断碰壁、最终 8 轮颗粒无收（eval_7 c19 恰恰靠 Writer 在 t2 主动纠偏假墙事实而在 t3 登顶 16/16）。"
        ),
    },
]

FEATURED_KEYS = set()
for _fc in FEATURED_CASES:
    FEATURED_KEYS.add((_fc["eval_step"], _fc["chain_idx"]))
    if _fc.get("compare_with"):
        FEATURED_KEYS.add((_fc["compare_with"][0], _fc["compare_with"][1]))


def parse_prompt_grid(user_text: str):
    """Extract initial '*' cells (0-based [r, c]) from the 6x6 ASCII grid in the user prompt."""
    stars = []
    for line in user_text.splitlines():
        m = re.match(r"^\s*([1-6])\s+([.#SG*](?:\s+[.#SG*]){5})\s*$", line)
        if m:
            r = int(m.group(1)) - 1
            toks = m.group(2).split()
            for c, ch in enumerate(toks):
                if ch in ("*", "S", "G"):
                    stars.append([r, c])
    return stars


def validate_board(stars_set, walls_set, size=6):
    """Validate a 6x6 snake path from S=(5,0) to G=(0,5). Returns (valid, length, reason, where)."""
    S = (size - 1, 0)
    G = (0, size - 1)
    marked = set(stars_set) | {S, G}
    marked -= walls_set

    def nbrs(r, c):
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) in marked:
                out.append((nr, nc))
        return out

    if len(nbrs(*S)) != 1:
        return False, 0, "end_degree", list(S)
    if len(nbrs(*G)) != 1:
        return False, 0, "end_degree", list(G)

    for cell in marked:
        if cell in (S, G):
            continue
        deg = len(nbrs(*cell))
        if deg > 2:
            return False, 0, "touches", list(cell)
        if deg < 2:
            return False, 0, "dead_end", list(cell)

    # Walk from S
    vis = {S}
    cur = S
    while True:
        ns = [x for x in nbrs(*cur) if x not in vis]
        if not ns:
            break
        cur = ns[0]
        vis.add(cur)
    if cur != G:
        return False, 0, "dead_end", list(cur)
    if len(vis) != len(marked):
        extra = next(iter(marked - vis))
        return False, 0, "extra_pieces", list(extra)
    return True, len(vis) - 1, None, None


def parse_act_transcript(text: str, default_start: list, walls_set: set, is_featured: bool, shown_len: int):
    parts = text.split("<|im_start|>")
    first_user = ""
    for p in parts:
        if p.startswith("user\n"):
            first_user = p[len("user\n"):].replace("<|im_end|>", "")
            break
    given = parse_prompt_grid(first_user)
    if not given:
        given = [list(v) for v in default_start]

    board = {(r, c) for r, c in given}
    steps = []
    pending = []
    toggles = []
    subs = []
    tot_think_chars = 0
    first_think_mem = False
    any_think_mem = False

    # skip system and initial user
    seen_first_user = False
    for p in parts:
        if p.startswith("user\n") and not seen_first_user:
            seen_first_user = True
            continue
        if p.startswith("assistant\n"):
            body = p[len("assistant\n"):]
            cut = "<|im_end|>" not in body
            body = body.replace("<|im_end|>", "")
            m = THINK_RE.search(body)
            th_full = m.group(1).strip() if m else ""
            th_len = len(th_full)
            tot_think_chars += th_len
            has_mem = bool(MEM_REF_RE.search(th_full))
            if len(steps) == 0 and has_mem:
                first_think_mem = True
            if has_mem:
                any_think_mem = True
            rest = body[m.end():] if m else body
            calls = []
            for fn, args in CALL_RE.findall(rest):
                a = {}
                for k, v in PARAM_RE.findall(args):
                    v = v.strip()
                    a[k] = int(v) if re.fullmatch(r"-?\d+", v) else v
                calls.append({"fn": fn, "args": a, "resp": None, "eff": None})
            has_sub_call = any(c["fn"] == "submit" for c in calls)
            if is_featured:
                think_cap = 5000 if (len(steps) == 0 or has_sub_call or has_mem) else 1200
            else:
                think_cap = 1200 if (len(steps) == 0 or has_sub_call) else 260
            th_trim = th_full if len(th_full) <= think_cap else (th_full[:think_cap] + f"\n… [省略，完整共 {th_len} 字符]")
            say = CALL_RE.sub("", rest).strip()
            steps.append({
                "th": th_trim,
                "thLen": th_len,
                "memRef": has_mem,
                "say": say[:400],
                "calls": calls,
                "cut": cut,
                "notes": [],
            })
            pending = calls
        elif p.startswith("user\n") and steps:
            body = p[len("user\n"):].replace("<|im_end|>", "")
            resps = RESP_RE.findall(body)
            if not resps:
                steps[-1]["notes"].append(body.strip()[:300])
                continue
            for c, r in zip(pending, resps):
                r_str = r.strip()
                c["resp"] = r_str[:400]
                if c["fn"] == "toggle":
                    mt = TOG_RE.search(r_str)
                    if mt:
                        rr, cc, ch = int(mt.group(1)) - 1, int(mt.group(2)) - 1, mt.group(3)
                        c["eff"] = [rr, cc, ch]
                        toggles.append((rr, cc))
                        if ch == "*":
                            board.add((rr, cc))
                        else:
                            board.discard((rr, cc))
                elif c["fn"] == "submit":
                    v, l, rsn, wh = validate_board(board, walls_set)
                    subs.append({"valid": v, "length": l, "reason": rsn, "where": wh, "resp": r_str[:220]})
            pending = []

    # Handle final pending submit if episode ended right on submit (no tool_response recorded)
    for c in pending:
        if c["fn"] == "toggle":
            r = c["args"].get("row")
            col = c["args"].get("col")
            if isinstance(r, int) and isinstance(col, int) and 1 <= r <= 6 and 1 <= col <= 6:
                rr, cc = r - 1, col - 1
                if (rr, cc) not in walls_set and (rr, cc) not in ((5, 0), (0, 5)):
                    if (rr, cc) in board:
                        board.discard((rr, cc))
                        c["eff"] = [rr, cc, "."]
                    else:
                        board.add((rr, cc))
                        c["eff"] = [rr, cc, "*"]
                    toggles.append((rr, cc))
        elif c["fn"] == "submit" and c["resp"] is None:
            v, l, rsn, wh = validate_board(board, walls_set)
            if v and l > shown_len:
                c["resp"] = f"a valid path of length {l} (episode ended here)"
            elif v:
                c["resp"] = f"a valid path of length {l}, not longer than {shown_len} (episode ended here)"
            else:
                c["resp"] = f"invalid: {rsn} (episode ended here)"
            subs.append({"valid": v, "length": l, "reason": rsn, "where": wh, "resp": c["resp"]})

    # Classify submits=0 failure mode
    n_calls = sum(len(s["calls"]) for s in steps)
    n_tog = len(toggles)
    uniq_tog = len(set(toggles))
    tog_counts = Counter(toggles)
    max_same = max(tog_counts.values()) if tog_counts else 0
    rep_ratio = (n_tog - uniq_tog) / n_tog if n_tog > 0 else 0.0
    sub0_cat = None
    if len(subs) == 0:
        if n_calls <= 10 or n_tog <= 4:
            sub0_cat = "A_长考少调"
        elif n_tog / max(n_calls, 1) <= 0.35:
            sub0_cat = "C_过度检查"
        elif rep_ratio >= 0.45 or max_same >= 4:
            sub0_cat = "B_反复toggle震荡"
        else:
            sub0_cat = "D_正常搜索超时"

    return {
        "given": given,
        "finalBoard": sorted([list(x) for x in board]),
        "steps": steps,
        "subs": subs,
        "totThink": tot_think_chars,
        "firstMemRef": first_think_mem,
        "anyMemRef": any_think_mem,
        "sub0Cat": sub0_cat,
    }


def extract_writer_think(wt: str, is_featured: bool) -> str:
    if not wt:
        return ""
    m = re.search(r"<think>\n?(.*?)(</think>|$)", wt, re.S)
    txt = m.group(1).strip() if m else ""
    cap = 5000 if is_featured else 1600
    if len(txt) > cap:
        return txt[:cap] + f"\n… [截断，完整共 {len(txt)} 字符]"
    return txt


def load_all():
    grids = {}
    for line in (DATA_ROOT / "heldout_streams_6x6.jsonl").open():
        if line.strip():
            g = json.loads(line)["metadata"]["grid"]
            grids[g["id"]] = g

    eval_steps = ["eval_7", "eval_15", "eval_23", "eval_31"]
    chains = []
    matrix = defaultdict(lambda: defaultdict(dict))  # grid_id -> eval_step -> summary

    for ev in eval_steps:
        ev_dir = DATA_ROOT / ev
        by_grid = defaultdict(list)
        for jp in sorted(ev_dir.glob("*.json")):
            d = json.load(jp.open())
            gid = d["stream"]["grid_id"]
            cidx = d["index"]
            g = grids[gid]
            walls_list = [[r, c] for r, row in enumerate(g["walls"]) for c, ch in enumerate(row) if ch == "#"]
            walls_set = {(r, c) for r, c in walls_list}
            gz = jp.with_name(jp.name.replace(".json", ".act_full.json.gz"))
            af_list = json.load(gzip.open(gz, "rt"))
            af_map = {x["trial_pos"]: x["text"] for x in af_list}
            is_feat = (ev, cidx) in FEATURED_KEYS

            turns = []
            prev_given = g["start"]
            for ep in d["episodes"]:
                tp = ep["trial_pos"]
                act_txt = af_map.get(tp, "")
                parsed = parse_act_transcript(act_txt, prev_given, walls_set, is_feat, ep["shown_len"])
                turns.append({
                    "turn": tp + 1,
                    "shown": ep["shown_len"],
                    "best": ep["best_len"],
                    "chainBest": ep["chain_best_len"],
                    "reward": round(float(ep["reward"]), 4),
                    "level": round(float(ep["level"]), 4),
                    "longer": bool(ep["gain"] > 0),
                    "end": ep["end"],
                    "calls": ep["n_calls"],
                    "ctx": ep["ctx_tokens"],
                    "memIn": ep.get("memory_in", ""),
                    "memOut": ep.get("memory_out", ""),
                    "wFin": ep.get("write_finish", ""),
                    "wTok": ep.get("write_tokens", 0),
                    "wThink": extract_writer_think(ep.get("writer_transcript", ""), is_feat),
                    "given": parsed["given"],
                    "finalBoard": parsed["finalBoard"],
                    "subs": parsed["subs"],
                    "steps": parsed["steps"],
                    "totThink": parsed["totThink"],
                    "firstMemRef": parsed["firstMemRef"],
                    "anyMemRef": parsed["anyMemRef"],
                    "sub0Cat": parsed["sub0Cat"],
                })
                if ep["gain"] > 0:
                    prev_given = parsed["finalBoard"]

            lvls = list(d["stream"]["levels"])
            while len(lvls) < 8:
                lvls.append(lvls[-1] if lvls else 0.0)
            auc = round(sum(lvls[:8]) / 8.0, 4)
            t8 = round(lvls[7], 4)
            hit_opt = next((t["turn"] for t in turns if t["chainBest"] == g["oracle_len"]), None)
            sub0_cnt = sum(1 for t in turns if len(t["subs"]) == 0)
            bud_cnt = sum(1 for t in turns if t["end"] == "budget")

            ch_obj = {
                "eval": ev,
                "grid": gid,
                "chain": cidx,
                "kind": g["kind"],
                "len0": g["len0"],
                "opt": g["oracle_len"],
                "escape": g.get("escape"),
                "walls": walls_list,
                "oracle": g["oracle"],
                "auc": auc,
                "t8": t8,
                "finalLen": d["stream"]["final_len"],
                "optTurn": hit_opt,
                "sub0": sub0_cnt,
                "bud": bud_cnt,
                "nEps": len(turns),
                "featured": is_feat,
                "turns": turns,
            }
            chains.append(ch_obj)
            by_grid[gid].append(ch_obj)

        for gid, chs in by_grid.items():
            chs.sort(key=lambda x: x["chain"])
            matrix[gid][ev] = {
                "auc": round(sum(x["auc"] for x in chs) / len(chs), 3),
                "t8": round(sum(x["t8"] for x in chs) / len(chs), 3),
                "opts": sum(1 for x in chs if x["optTurn"] is not None),
                "chains": [
                    {
                        "chain": x["chain"],
                        "finalLen": x["finalLen"],
                        "opt": x["opt"],
                        "optTurn": x["optTurn"],
                        "auc": round(x["auc"], 3),
                        "sub0": x["sub0"],
                        "nEps": x["nEps"],
                    }
                    for x in chs
                ],
            }

    chains.sort(key=lambda x: (["eval_31", "eval_23", "eval_15", "eval_7"].index(x["eval"]), x["grid"], x["chain"]))
    grid_order = sorted(grids.keys())
    matrix_rows = []
    for gid in grid_order:
        g = grids[gid]
        row = {
            "grid": gid,
            "kind": g["kind"],
            "opt": g["oracle_len"],
            "escape": g.get("escape"),
            "evals": {ev: matrix[gid][ev] for ev in eval_steps},
            "deltaAuc": round(matrix[gid]["eval_31"]["auc"] - matrix[gid]["eval_7"]["auc"], 3),
        }
        matrix_rows.append(row)

    return {
        "evalSteps": eval_steps,
        "featured": FEATURED_CASES,
        "matrix": matrix_rows,
        "chains": chains,
    }


FINDINGS_HTML = """
<div class="find-grid">
  <div class="card">
    <h2>1. 宏观趋势与 12 题演化（eval_7 → eval_31）</h2>
    <table class="tbl">
      <thead><tr><th>Ckpt</th><th>总 AUC (adv/con)</th><th>总 t8 (adv/con)</th><th>最优链</th><th>eps</th><th>零提交</th><th>截断</th></tr></thead>
      <tbody>
        <tr><td>eval_7</td><td>0.534 (0.487 / 0.581)</td><td>0.792 (0.745 / 0.838)</td><td>24/36</td><td>188</td><td>47.3%</td><td>72.9%</td></tr>
        <tr><td>eval_15</td><td>0.464 (0.474 / 0.455)</td><td>0.725 (0.708 / 0.741)</td><td>21/36</td><td>213</td><td>52.6%</td><td>75.6%</td></tr>
        <tr><td>eval_23</td><td>0.530 (0.497 / 0.563)</td><td>0.738 (0.676 / 0.801)</td><td>23/36</td><td>188</td><td>50.5%</td><td>69.7%</td></tr>
        <tr class="hi"><td><b>eval_31</b></td><td><b>0.600 (0.571 / 0.629)</b></td><td><b>0.803 (0.769 / 0.838)</b></td><td>23/36</td><td><b>175</b></td><td><b>45.7%</b></td><td><b>69.1%</b></td></tr>
      </tbody>
    </table>
    <ul class="bul-list">
      <li><b>t2 暴涨是核心引擎</b>：eval_31 在 t1（0.155）不占优，但 <b>t2 单轮暴涨 +0.287（0.155→0.442）</b>；t2 零提交骤降至 <b>29.4%</b>（其他 ckpt 52.9–65.6%），constructive 题 t2 成功率飙至 <b>61.1%</b>（仅 1/18 零提交）。</li>
      <li><b>进步最大 vs 最大退步</b>：<code>00002-adv</code>（ΔAUC <b>+0.417</b>）、<code>00000-adv</code>（<b>+0.302</b>）、<code>00000-con</code>（<b>+0.281</b>，唯一攻克 18/18）；唯独 <code>00004-adv</code> 从 eval_23 起断崖下滑（<b>-0.569</b>，0/3 最优），根源在于「双锁拓扑 + 假墙幻觉毒化 + 右翼局部震荡」。</li>
    </ul>
  </div>

  <div class="card">
    <h2>2. ACT 行为结构性转变（43,867 次工具调用）</h2>
    <table class="tbl">
      <thead><tr><th>指标</th><th>eval_7</th><th>eval_15</th><th>eval_23</th><th><b>eval_31</b></th></tr></thead>
      <tbody>
        <tr><td>平均调用 / ep</td><td>46.7</td><td>58.4</td><td>62.7</td><td><b>62.0</b></td></tr>
        <tr><td><code>getNeighbours</code> 占比</td><td>9.3%</td><td>13.5%</td><td>15.4%</td><td><b>17.9%</b></td></tr>
        <tr><td>多工具批调用轮占比</td><td>19.3%</td><td>13.9%</td><td>5.9%</td><td><b>2.9%</b></td></tr>
        <tr><td>单块 &lt;think&gt; 均字符</td><td>1,835</td><td>1,203</td><td>915</td><td><b>881</b></td></tr>
        <tr><td><code>valid_longer</code> / <code>touches</code></td><td>42.7% / 29.8%</td><td>41.5% / 27.4%</td><td>42.4% / 22.7%</td><td><b>45.9% / 23.3%</b></td></tr>
        <tr><td>t2 首块显式引用 memory</td><td>6.2%</td><td>20.6%</td><td>24.2%</td><td><b>26.5%</b>（t3 38.5%）</td></tr>
      </tbody>
    </table>
    <ul class="bul-list">
      <li><b>从「长独白+批改图」演化为「微步查验+单步编辑」</b>：块数 +82%（32.6→59.4），单块思考长度腰斩，<code>getNeighbours</code> 占比翻倍，<code>touches</code> 报错与 <code>valid_not_longer</code> 均明显下降（但 <code>end_degree</code> 从 5.3% 升至 11.3%）。</li>
      <li><b>首块主动读 Memory 确实有效</b>：eval_31（t2–t8）首块引用 memory 的 episode 成功率 <b>33.3%</b>，高于未引用者 <b>26.6%</b>。</li>
    </ul>
  </div>

  <div class="card">
    <h2>3. <code>submits=0</code> 截断死因精确分类（375 条零提交）</h2>
    <table class="tbl">
      <thead><tr><th>死因类别</th><th>eval_7 (89)</th><th>eval_15 (111)</th><th>eval_23 (95)</th><th><b>eval_31 (80)</b></th></tr></thead>
      <tbody>
        <tr><td>A. 长考少调（calls≤10 或 tog≤4）</td><td>10.1%</td><td>3.6%</td><td>6.3%</td><td><b>5.0%</b></td></tr>
        <tr class="hi"><td><b>B. 反复 toggle 震荡</b>（同格≥4次或重复≥45%）</td><td>34.8%</td><td>55.0%</td><td>53.7%</td><td><b>50.0%</b></td></tr>
        <tr class="hi"><td><b>C. 过度检查循环</b>（toggle≤35%，calls 均 72）</td><td>15.7%</td><td>24.3%</td><td>21.1%</td><td><b>30.0%</b></td></tr>
        <tr><td>D. 正常搜索超时</td><td>39.3%</td><td>17.1%</td><td>18.9%</td><td>15.0%</td></tr>
      </tbody>
    </table>
    <ul class="bul-list">
      <li><b>核心反转发现</b>：eval_31 的零提交<b>不是</b>「上来空想不调工具」（A 类仅 5%），而是 <b>80% 死于完美主义式的反复 toggle 震荡（50%）与过度局部检查（30%）</b>——平均调了 72–76 次工具却一直不敢按 <code>submit</code>。</li>
    </ul>
  </div>

  <div class="card" id="memFindingsCard">
    <h2>4. Memory 内容质量与演化（WRITE 分析）</h2>
    __MEMORY_FINDINGS__
  </div>
</div>
"""

MEMORY_FINDINGS_DEFAULT = """
    <table class="tbl">
      <thead><tr><th>Memory / WRITE 指标</th><th>eval_7 (188)</th><th>eval_15 (213)</th><th>eval_23 (188)</th><th><b>eval_31 (175)</b></th></tr></thead>
      <tbody>
        <tr><td><code>memory_out</code> 均字符 / >3500ch 占比</td><td>2,482 / 7.4%</td><td>2,670 / 12.2%</td><td>3,036 / 27.1%</td><td><b>2,922 / 24.0%</b></td></tr>
        <tr><td><code>write_tokens</code> 均值 / 截断次数</td><td>7,540 / 1</td><td>7,196 / 2</td><td>7,062 / 1</td><td><b>6,376 (-15%) / 0</b></td></tr>
        <tr><td>3-section 精确模板遵循度</td><td>97.9%</td><td>98.1%</td><td>98.4%</td><td><b>98.9%</b></td></tr>
        <tr class="hi"><td><b>旧条目保留率 / 大幅重写率 (&lt;0.3)</b></td><td>24.3% / 66.4%</td><td>37.4% / 40.7%</td><td>53.4% / 27.6%</td><td><b>49.9% / 24.5%</b></td></tr>
        <tr class="hi"><td><b>虚假墙坐标声明率</b>（空地说成墙）</td><td>5.04% (18 ep)</td><td>1.46% (6 ep)</td><td>1.51% (6 ep)</td><td><b>1.33% (5 ep, -74%)</b></td></tr>
        <tr><td>含任意严格事实错误 ep 占比</td><td>10.1%</td><td>3.8%</td><td>5.3%</td><td>5.7%（含 c14 连续4轮 G(1,5)）</td></tr>
        <tr><td><code>General Moves</code> 含具体坐标占比 / ≥8步链</td><td>49.6% / 11.7%</td><td>55.7% / 6.6%</td><td>46.0% / 13.8%</td><td><b>55.8% / 4.0%</b></td></tr>
      </tbody>
    </table>
    <ul class="bul-list">
      <li><b>学会了什么</b>：从 <code>eval_7</code> 的跨轮推倒重写（丢弃 75.7% 旧条目）演化为 <b>增量式实验日志</b>（旧条目保留翻倍至 ~50%）；<code>write_tokens</code> 降 15.4% 且零截断；假墙幻觉降 74%；且成为高效「未提交长路径缓存」（上轮打出更长路径未提交时，下轮兑现率达 <b>53.7% vs 23.3%</b>，<code>eval_31</code> 达 <b>5/6 = 83.3%</b>）。</li>
      <li><b>后期破局关键</b>：僵持阶段（<code>tp≥4</code>）含具体坐标改造指令的记忆比不含者下轮提分率高 <b>+17 pp（79% vs 62%）</b>，而泛泛写「避免/失败」无增益。</li>
      <li><b>核心短板（双刃剑）</b>：缺压缩与勘误能力（Append-Only 膨胀至 4.5–6.4K 字符），一旦早期写进小错（如 <code>G(1,5)</code> 或假墙）会被原样继承 4–6 轮；<code>General Moves</code> 仍有一半绑定具体坐标，缺少完整路径串与奇偶性全局规划。</li>
    </ul>
    <h3 style="font-size:13.5px;margin:12px 0 6px">代表性 Memory 原话摘录（点击直达对应轮）</h3>
    <div style="display:flex;flex-direction:column;gap:6px;font-size:12.5px">
      <div style="background:var(--soft);padding:7px 10px;border-radius:6px;border-left:3px solid var(--err)">
        <button class="ch-pill" onclick="openChain('eval_7',0,0,null)">eval_7 · 00000-adv · c0 · t1</button> <b>早期规则幻觉</b>：建议 <code>wall toggle</code>（违反规则），<code>eval_15</code> 后消失。
      </div>
      <div style="background:var(--soft);padding:7px 10px;border-radius:6px;border-left:3px solid var(--err)">
        <button class="ch-pill" onclick="openChain('eval_15',23,5,null)">eval_15 · 00004-con · c23 · t6</button> <b>伪造工具验证</b>：声称 <i>"Tool queries confirm Cell (5,5) is free"</i>（实为真墙 # 且从未查询）。
      </div>
      <div style="background:var(--soft);padding:7px 10px;border-radius:6px;border-left:3px solid var(--add)">
        <button class="ch-pill" onclick="openChain('eval_23',2,5,null)">eval_23 · 00000-adv · c2 · t6</button> <b>高质量死胡同剪枝</b>：精准指出 <code>(5,6)/(6,6)</code> 压爆 <code>(5,5)</code> 度约束，下轮 16→18 命中 Oracle。
      </div>
      <div style="background:var(--soft);padding:7px 10px;border-radius:6px;border-left:3px solid var(--add)">
        <button class="ch-pill" onclick="openChain('eval_31',1,1,null)">eval_31 · 00000-adv · c1 · t2</button> <b>精炼瓶颈建模</b>：将 <code>(5,5)</code> 定性为 <i>"thin connection"</i>，下轮 12→18 一步登顶。
      </div>
      <div style="background:var(--soft);padding:7px 10px;border-radius:6px;border-left:3px solid var(--purple)">
        <button class="ch-pill" onclick="openChain('eval_31',14,3,null)">eval_31 · 00002-adv · c14 · t4</button> <b>Append-Only 两面性</b>：同一篇记忆既精准指导清 <code>(5,4)</code> 夺得 14 步 Oracle，又原样保留了 4 轮 <code>G(1,5)</code> 笔误。
      </div>
    </div>
"""


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GridPath 6×6 (32K RIME abs_gain) — Held-Out Eval Case Study & Trajectory Viewer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;600;700&display=swap">
<style>
:root {
  --bg:#f4f4ef; --card:#ffffff; --ink:#191918; --ink2:#4f4e4a; --ink3:#87857f; --line:#e1dfd8;
  --cell:#ecebe4; --soft:#f6f5f0; --rowline:#efeee8; --same-bg:#e8e7e0;
  --path:#2563eb; --path-bg:#dbeafe; --add:#16a34a; --add-bg:#dcfce7; --add-ink:#166534;
  --del:#ea580c; --err:#dc2626; --err-bg:#fee2e2; --err-ink:#991b1b;
  --wall:#3f3f3c; --hl:#eab308; --new-line:#ecfdf5; --accent:#c81e3a; --nudge:#a16207; --on-strong:#ffffff;
  --purple:#7c3aed; --purple-bg:#f3e8ff;
  --sans:"IBM Plex Sans",-apple-system,"PingFang SC","Noto Sans SC","Microsoft YaHei",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg:#131312; --card:#1c1c1a; --ink:#ecebe6; --ink2:#b3b1ab; --ink3:#83817b; --line:#31302c;
    --cell:#292825; --soft:#22211e; --rowline:#272623; --same-bg:#2d2c28;
    --path:#60a5fa; --path-bg:#1e3a5f; --add:#34d399; --add-bg:#143829; --add-ink:#86efac;
    --del:#fb923c; --err:#f87171; --err-bg:#451a1a; --err-ink:#fca5a5;
    --wall:#807e77; --hl:#facc15; --new-line:#153126; --accent:#fb7185; --nudge:#eab308; --on-strong:#ffffff;
    --purple:#c084fc; --purple-bg:#3b1d5e;
    color-scheme:dark;
  }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.55 var(--sans); }
header { position:sticky; top:0; z-index:20; background:var(--card); border-bottom:1px solid var(--line); padding:10px 18px; display:flex; flex-wrap:wrap; align-items:center; gap:10px 16px; }
header h1 { font-size:15.5px; margin:0; font-weight:700; letter-spacing:-0.01em; }
.nav { display:flex; gap:6px; flex-wrap:wrap; }
.nav button { font:inherit; font-size:13px; font-weight:600; border:1px solid var(--line); background:var(--card); color:var(--ink2); padding:5px 12px; border-radius:8px; cursor:pointer; }
.nav button.on { background:var(--ink); color:var(--bg); border-color:var(--ink); }
.nav button:hover:not(.on) { border-color:var(--ink3); }
main { max-width:1760px; margin:0 auto; padding:14px 18px 48px; }
.view { display:none; }
.view.on { display:block; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; min-width:0; }
.card h2 { font-size:14.5px; margin:0 0 10px; font-weight:700; display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
.card h2 small { font-weight:400; color:var(--ink2); font-size:12px; }
.note { font-size:12px; color:var(--ink3); }
.badge { display:inline-block; font-size:11px; padding:1px 7px; border-radius:999px; font-weight:600; white-space:nowrap; }
.b-ok { background:var(--add-bg); color:var(--add-ink); }
.b-same { background:var(--same-bg); color:var(--ink2); }
.b-bad { background:var(--err-bg); color:var(--err-ink); }
.b-purp { background:var(--purple-bg); color:var(--purple); }
.b-blue { background:var(--path-bg); color:var(--path); }

/* Case Studies Grid */
.cat-bar { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }
.cat-bar button { font:inherit; font-size:13px; border:1px solid var(--line); background:var(--card); color:var(--ink2); padding:4px 12px; border-radius:999px; cursor:pointer; }
.cat-bar button.on { background:var(--accent); color:var(--on-strong); border-color:var(--accent); }
.cs-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(460px, 1fr)); gap:14px; }
.cs-card { display:flex; flex-direction:column; gap:8px; border-left:4px solid var(--line); }
.cs-card.cat-ok { border-left-color:var(--add); }
.cs-card.cat-climb { border-left-color:var(--path); }
.cs-card.cat-bad { border-left-color:var(--err); }
.cs-card.cat-warn { border-left-color:var(--del); }
.cs-card.cat-purp { border-left-color:var(--purple); }
.cs-head { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.cs-title { font-weight:700; font-size:14.5px; }
.cs-meta { font-family:var(--mono); font-size:12px; color:var(--ink2); display:flex; flex-wrap:wrap; gap:6px 12px; }
.cs-sum { font-size:13.2px; color:var(--ink); line-height:1.6; }
.cs-actions { display:flex; gap:8px; flex-wrap:wrap; margin-top:auto; padding-top:4px; }
.btn { font:inherit; font-size:12.5px; font-weight:600; border:1px solid var(--line); background:var(--soft); color:var(--ink); padding:5px 11px; border-radius:7px; cursor:pointer; }
.btn:hover { border-color:var(--ink3); }
.btn.primary { background:var(--ink); color:var(--bg); border-color:var(--ink); }

/* Explorer Bar */
.exp-bar { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; margin-bottom:10px; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 14px; }
.exp-bar select { font:inherit; font-size:13px; padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:var(--card); color:var(--ink); }
.exp-bar label { font-size:12.5px; color:var(--ink2); display:inline-flex; align-items:center; gap:5px; }
.case-banner { background:var(--soft); border:1px solid var(--line); border-left:4px solid var(--accent); border-radius:8px; padding:10px 14px; margin-bottom:10px; font-size:13px; }
.case-banner b { color:var(--accent); }
.timeline { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px; }
.chip { min-width:74px; border:1px solid var(--line); background:var(--card); border-radius:8px; padding:5px 8px; text-align:center; cursor:pointer; user-select:none; }
.chip .t { font-size:11px; color:var(--ink3); }
.chip .v { font-weight:700; font-family:var(--mono); font-size:14px; }
.chip .sub { font-size:10.5px; color:var(--ink2); font-family:var(--mono); }
.chip.up { border-color:var(--add); background:var(--add-bg); }
.chip.opt .v::after { content:" ★"; color:var(--add); }
.chip.zero { border-style:dashed; border-color:var(--err); }
.chip.sel { outline:2.5px solid var(--accent); outline-offset:1px; }
.chip.hl-turn { box-shadow:inset 0 -3px 0 var(--hl); }

/* 3-col explorer layout */
.cols { display:grid; grid-template-columns:minmax(310px, 360px) minmax(0, 1fr) minmax(0, 1.05fr); gap:14px; align-items:start; }
@media (max-width:1280px) { .cols { grid-template-columns:minmax(300px, 360px) minmax(0, 1fr); } .col3 { grid-column:1 / -1; } }
@media (max-width:820px) { .cols { grid-template-columns:1fr; } }

/* 6x6 Grid */
.grid6 { display:grid; grid-template-columns:22px repeat(6, minmax(0, 1fr)); gap:4px; max-width:320px; margin:4px auto 8px; }
.grid6 .lab { font-size:11.5px; color:var(--ink3); display:flex; align-items:center; justify-content:center; font-family:var(--mono); }
.cell { aspect-ratio:1; border-radius:6px; background:var(--cell); position:relative; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:15px; transition:transform .08s; }
.cell.wall { background:var(--wall); }
.cell.path { background:var(--path-bg); }
.cell.path::before { content:""; width:42%; height:42%; border-radius:50%; background:var(--path); }
.cell.sg { background:var(--path); color:var(--on-strong); }
.cell.add { background:var(--add-bg); }
.cell.add::before { content:"+"; color:var(--add); font-size:18px; font-weight:700; }
.cell.del { box-shadow:inset 0 0 0 2px var(--del); }
.cell.del::after { content:""; position:absolute; left:18%; right:18%; top:50%; height:2px; background:var(--del); transform:rotate(-45deg); }
.cell.err-cell { box-shadow:inset 0 0 0 2.5px var(--err); }
.cell .err { position:absolute; top:-5px; right:-5px; background:var(--err); color:var(--on-strong); font-size:10px; line-height:15px; min-width:15px; height:15px; border-radius:8px; padding:0 3px; z-index:2; }
.cell .opt { position:absolute; width:24%; height:24%; border-radius:50%; border:2px solid var(--ink); bottom:7%; left:7%; }
.cell.hl { outline:3px solid var(--hl); outline-offset:1px; z-index:3; transform:scale(1.04); }
.cell.tog-hit { outline:3px solid var(--accent); outline-offset:1px; z-index:4; }
.replay-box { background:var(--soft); border:1px solid var(--line); border-radius:8px; padding:8px 10px; margin:8px 0; font-size:12px; }
.replay-box input[type="range"] { width:100%; margin:4px 0; accent-color:var(--accent); }
.legend { display:flex; flex-wrap:wrap; gap:4px 12px; font-size:11.5px; color:var(--ink2); margin:6px 0; }
.legend i { display:inline-block; width:11px; height:11px; border-radius:3px; vertical-align:-2px; margin-right:4px; }
.sw-path{background:var(--path);} .sw-add{background:var(--add-bg);box-shadow:inset 0 0 0 2px var(--add);} .sw-del{box-shadow:inset 0 0 0 2px var(--del);} .sw-err{background:var(--err);} .sw-wall{background:var(--wall);}
.subs { margin:8px 0 0; padding:0; list-style:none; }
.subs li { padding:4px 0; border-top:1px dashed var(--line); font-size:12.5px; }
.subs li:first-child { border-top:0; }

/* Memory & ACT panels */
.tabs { display:flex; gap:5px; margin-bottom:8px; flex-wrap:wrap; }
.tabs button { font:inherit; font-size:12.5px; border:1px solid var(--line); background:var(--card); border-radius:6px; padding:3px 10px; cursor:pointer; color:var(--ink2); }
.tabs button.on { background:var(--ink); color:var(--bg); border-color:var(--ink); }
.mem { font-size:12.8px; max-height:68vh; overflow:auto; }
.mem h4 { font-size:13px; margin:10px 0 4px; color:var(--ink); }
.mem .ln { padding:2px 6px; border-left:3px solid transparent; white-space:pre-wrap; overflow-wrap:anywhere; }
.mem .ln.new { background:var(--new-line); border-left-color:var(--add); }
.mem .ln.bul { padding-left:16px; text-indent:-10px; }
.co { border-bottom:1px dotted var(--ink3); cursor:help; font-family:var(--mono); font-size:12px; }
.co.wrong { color:var(--err-ink); background:var(--err-bg); border-bottom:1.5px solid var(--err); padding:0 2px; border-radius:3px; font-weight:600; }
details { margin-top:8px; }
details summary { cursor:pointer; color:var(--ink2); font-size:12.5px; }
.removed .ln { color:var(--ink3); text-decoration:line-through; }

.act-list { max-height:68vh; overflow:auto; display:flex; flex-direction:column; gap:6px; }
.act-step { border:1px solid var(--line); border-radius:8px; padding:7px 10px; background:var(--card); cursor:pointer; }
.act-step:hover { border-color:var(--ink3); }
.act-step.active-step { border-color:var(--accent); box-shadow:0 0 0 1px var(--accent); }
.act-step.has-sub { border-left:4px solid var(--accent); }
.act-step-hdr { display:flex; justify-content:space-between; align-items:center; gap:6px; font-size:12px; color:var(--ink2); margin-bottom:4px; }
.think-pre { white-space:pre-wrap; overflow-wrap:anywhere; font-size:12px; color:var(--ink2); background:var(--soft); padding:7px 9px; border-radius:6px; max-height:240px; overflow:auto; margin:4px 0; font-family:var(--sans); line-height:1.48; }
.call-row { font-size:12px; font-family:var(--mono); padding:3px 0; border-top:1px solid var(--rowline); }
.call-fn { font-weight:700; color:var(--path); }
.call-fn.sub-fn { color:var(--accent); }
.call-resp { color:var(--ink2); font-size:11.5px; white-space:pre-wrap; overflow-wrap:anywhere; margin-top:2px; }

/* Matrix & Findings Tables */
.tbl { width:100%; border-collapse:collapse; font-size:12.8px; }
.tbl th, .tbl td { border-bottom:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:middle; }
.tbl th { font-weight:700; color:var(--ink2); background:var(--soft); position:sticky; top:0; }
.tbl tr.hi td { background:var(--new-line); }
.cell-heat { border-radius:6px; padding:5px 7px; font-family:var(--mono); font-size:12px; }
.ch-pills { display:flex; gap:4px; flex-wrap:wrap; margin-top:4px; }
.ch-pill { font-family:var(--mono); font-size:11px; border:1px solid var(--line); background:var(--card); color:var(--ink); border-radius:5px; padding:1px 6px; cursor:pointer; }
.ch-pill:hover { border-color:var(--accent); color:var(--accent); }
.ch-pill.is-opt { border-color:var(--add); background:var(--add-bg); color:var(--add-ink); font-weight:600; }
.ch-pill.is-zero { border-color:var(--err); background:var(--err-bg); color:var(--err-ink); }
.find-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(540px, 1fr)); gap:14px; }
.bul-list { margin:10px 0 0; padding-left:18px; font-size:13px; color:var(--ink); }
.bul-list li { margin-bottom:5px; }
#tip { position:fixed; pointer-events:none; background:var(--ink); color:var(--bg); font-size:12px; padding:4px 9px; border-radius:6px; z-index:100; max-width:340px; }
</style>
</head>
<body>
<header>
  <h1>GridPath 6×6 · 32K RIME (abs_gain) — Held-Out Eval Viewer</h1>
  <nav class="nav" id="mainNav">
    <button data-v="cases" class="on">精选 Case Studies (8)</button>
    <button data-v="explorer">轨迹与 Memory 浏览器 (144 链)</button>
    <button data-v="matrix">12 题 × 4 Ckpt 全景矩阵</button>
    <button data-v="findings">全局定量洞察</button>
  </nav>
  <span class="note">支持 6×6 逐步回放 · 坐标悬停查真值 · Memory 坐标幻觉标红 · ← → 切轮</span>
</header>

<main>
  <section id="v-cases" class="view on">
    <div class="cat-bar" id="catBar"></div>
    <div class="cs-grid" id="csGrid"></div>
  </section>

  <section id="v-explorer" class="view">
    <div class="exp-bar">
      <label>Ckpt <select id="selEval"></select></label>
      <label>网格 <select id="selGrid"></select></label>
      <label>链 <select id="selChain"></select></label>
      <button class="btn" id="btnCompare" hidden>切换对照链</button>
      <span id="chainMeta" class="note" style="margin-left:auto"></span>
    </div>
    <div id="caseBanner" class="case-banner" hidden></div>
    <div id="timeline" class="timeline"></div>
    <div class="cols">
      <div class="card col1">
        <h2 id="gridTitle"></h2>
        <div class="grid6" id="grid6"></div>
        <div class="replay-box">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <span><b>ACT 步进回放</b>：<span id="repLabel">回合开始状态</span></span>
            <div>
              <button class="btn" style="padding:2px 7px" id="repPrev">◀</button>
              <button class="btn" style="padding:2px 7px" id="repNext">▶</button>
              <button class="btn" style="padding:2px 7px" id="repReset">起点</button>
            </div>
          </div>
          <input type="range" id="repRange" min="0" max="0" value="0">
        </div>
        <div class="legend">
          <span><i class="sw-path"></i>路径 *</span>
          <span><i class="sw-add"></i>本轮新增</span>
          <span><i class="sw-del"></i>本轮删去</span>
          <span><i class="sw-err"></i>提交报错格</span>
          <span><i class="sw-wall"></i>墙 #</span>
        </div>
        <label style="font-size:12.5px;color:var(--ink2);cursor:pointer;display:inline-flex;gap:5px;align-items:center">
          <input type="checkbox" id="optTog"> 叠加一条 6×6 最优路径（○）
        </label>
        <ul class="subs" id="subs"></ul>
        <div class="note" id="turnMeta" style="margin-top:8px"></div>
      </div>

      <div class="card col2">
        <h2>Memory &amp; Writer <small id="memNote"></small></h2>
        <div class="tabs" id="memTabs">
          <button data-k="after" class="on">本轮写的 Memory (after)</button>
          <button data-k="before">本轮读的 Memory (before)</button>
          <button data-k="wthink">Writer 思考过程</button>
        </div>
        <label style="font-size:12.5px;color:var(--ink2);cursor:pointer;display:inline-flex;gap:5px;align-items:center;margin-bottom:6px">
          <input type="checkbox" id="hallucTog" checked> 自动标红坐标幻觉（假墙 / 把墙说成空地）
        </label>
        <div class="mem" id="memBox"></div>
        <details class="removed" id="removedBox"><summary id="removedSum"></summary><div class="mem" id="removedMem"></div></details>
      </div>

      <div class="card col3">
        <h2>ACT 思考与工具调用 <small id="actNote"></small></h2>
        <div class="tabs" id="actFilters">
          <button data-f="all" class="on">全部步骤</button>
          <button data-f="edits">仅编辑与提交</button>
          <button data-f="mem">含 Memory 引用</button>
          <button data-f="toggleThink" id="btnExpandThink">展开全部思考</button>
        </div>
        <div id="actBadges" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px"></div>
        <div class="act-list" id="actList"></div>
      </div>
    </div>
  </section>

  <section id="v-matrix" class="view">
    <div class="card" style="overflow:auto">
      <h2>12 张 Held-Out 6×6 网格 × 4 个 Checkpoint 全景矩阵 <small>点击任意链标签（如 c12）直达轨迹回放</small></h2>
      <table class="tbl" id="matrixTbl"></table>
    </div>
  </section>

  <section id="v-findings" class="view">
    __FINDINGS_HTML__
  </section>
</main>
<div id="tip" hidden></div>

<script id="viewer-data-gz" type="application/gzip-base64">__DATA_GZ__</script>
<script>
let D = null;
async function loadData() {
  const b64 = document.getElementById('viewer-data-gz').textContent.trim();
  const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([bin]).stream().pipeThrough(ds);
  const txt = await new Response(stream).text();
  return JSON.parse(txt);
}
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const key = (r,c) => r + ',' + c;
const REASON = {touches:'touches（自交，邻居>2）', dead_end:'dead_end（断路，邻居<2）', extra_pieces:'extra_pieces（游离 *）', end_degree:'end_degree（S/G 邻居数≠1）'};
const ENDS = {submits_used:'2 次提交用完', budget:'32K 预算截断', optimum:'达成最优长度', call_limit:'调用上限', stopped:'模型停止'};

let curChain = null, curTurnIdx = 0, memTab = 'after', actFilter = 'all', expandAllThink = false;
let curReplayStep = 0; // 0 = start of turn, 1..K = after step k-1
let curCompareTarget = null;
let curCase = null;

// Navigation
$('mainNav').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  switchView(b.dataset.v);
};
function switchView(v) {
  document.querySelectorAll('#mainNav button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('on', s.id === 'v-' + v));
}

// Lookup helper
function findChain(ev, chainIdx) {
  return D.chains.find(c => c.eval === ev && c.chain === chainIdx);
}

// 1. Render Case Studies
let activeCat = '全部';
function renderCases() {
  const cats = ['全部', '成功突破', '渐进爬坡', '退步剖析', '顽固截断', 'Memory 误导'];
  const cb = $('catBar'); cb.innerHTML = '';
  cats.forEach(c => {
    const b = document.createElement('button');
    b.textContent = c + (c === '全部' ? ` (${D.featured.length})` : ` (${D.featured.filter(x=>x.category===c).length})`);
    b.className = c === activeCat ? 'on' : '';
    b.onclick = () => { activeCat = c; renderCases(); };
    cb.appendChild(b);
  });
  const grid = $('csGrid'); grid.innerHTML = '';
  const catCls = {'成功突破':'cat-ok','渐进爬坡':'cat-climb','退步剖析':'cat-bad','顽固截断':'cat-warn','Memory 误导':'cat-purp'};
  const badgeCls = {'成功突破':'b-ok','渐进爬坡':'b-blue','退步剖析':'b-bad','顽固截断':'b-bad','Memory 误导':'b-purp'};
  D.featured.filter(f => activeCat === '全部' || f.category === activeCat).forEach(f => {
    const ch = findChain(f.eval_step, f.chain_idx);
    const cmp = f.compare_with ? findChain(f.compare_with[0], f.compare_with[1]) : null;
    const card = document.createElement('div');
    card.className = 'card cs-card ' + (catCls[f.category] || '');
    card.innerHTML = `
      <div class="cs-head">
        <div class="cs-title">${esc(f.title)}</div>
        <span class="badge ${badgeCls[f.category] || 'b-same'}">${esc(f.category)}</span>
      </div>
      <div class="cs-meta">
        <span><b>${f.eval_step}</b> · ${f.grid_id} · c${f.chain_idx}</span>
        ${ch ? `<span>${ch.len0}→<b>${ch.finalLen}/${ch.opt}</b> · AUC=<b>${ch.auc.toFixed(3)}</b> · sub0=${ch.sub0}/${ch.nEps}</span>` : ''}
        ${cmp ? `<span style="color:var(--ink3)">对照 ${cmp.eval} c${cmp.chain}: ${cmp.finalLen}/${cmp.opt} (AUC=${cmp.auc.toFixed(3)})</span>` : ''}
      </div>
      <div class="cs-sum">${esc(f.summary_zh)}</div>
      <div class="cs-actions">
        <button class="btn primary" data-go="main">进入回放（关键轮 t${f.highlight_turns.join(',t')}）</button>
        ${cmp ? `<button class="btn" data-go="cmp">对比 ${cmp.eval} c${cmp.chain}</button>` : ''}
      </div>
    `;
    card.querySelector('[data-go="main"]').onclick = () => openChain(f.eval_step, f.chain_idx, (f.highlight_turns[0] || 1) - 1, f);
    const cmpBtn = card.querySelector('[data-go="cmp"]');
    if (cmpBtn && cmp) cmpBtn.onclick = () => openChain(cmp.eval, cmp.chain, 0, f, [f.eval_step, f.chain_idx]);
    grid.appendChild(card);
  });
}

// 2. Render 12x4 Matrix
function heatColor(v) {
  if (v >= 0.80) return 'background:var(--add-bg);color:var(--add-ink)';
  if (v >= 0.55) return 'background:var(--path-bg);color:var(--path)';
  if (v >= 0.30) return 'background:var(--same-bg);color:var(--ink)';
  return 'background:var(--err-bg);color:var(--err-ink)';
}
function renderMatrix() {
  const tbl = $('matrixTbl');
  let html = '<thead><tr><th>网格 ID (kind · opt · esc)</th>' +
    D.evalSteps.map(ev => `<th>${ev} (AUC / t8 / opt)</th>`).join('') +
    '<th>ΔAUC (31−7)</th></tr></thead><tbody>';
  D.matrix.forEach(row => {
    const dCls = row.deltaAuc >= 0.15 ? 'b-ok' : (row.deltaAuc <= -0.15 ? 'b-bad' : 'b-same');
    html += `<tr><td><b>${row.grid}</b><br><span class="note">${row.kind} · opt=${row.opt} · esc=${row.escape}</span></td>`;
    D.evalSteps.forEach(ev => {
      const cell = row.evals[ev];
      const pills = cell.chains.map(c => {
        const cls = c.optTurn ? 'is-opt' : (c.finalLen === 10 ? 'is-zero' : '');
        const tag = c.optTurn ? `c${c.chain}:★t${c.optTurn}` : `c${c.chain}:${c.finalLen}/${c.opt}`;
        return `<button class="ch-pill ${cls}" data-ev="${ev}" data-ch="${c.chain}">${tag}</button>`;
      }).join('');
      html += `<td><div class="cell-heat" style="${heatColor(cell.auc)}">AUC ${cell.auc.toFixed(3)} · t8 ${cell.t8.toFixed(3)} · ${cell.opts}/3★</div><div class="ch-pills">${pills}</div></td>`;
    });
    html += `<td><span class="badge ${dCls}">${row.deltaAuc >= 0 ? '+' : ''}${row.deltaAuc.toFixed(3)}</span></td></tr>`;
  });
  html += '</tbody>';
  tbl.innerHTML = html;
  tbl.onclick = e => {
    const p = e.target.closest('.ch-pill'); if (!p) return;
    openChain(p.dataset.ev, +p.dataset.ch, 0, null);
  };
}

// 3. Explorer controls
function initExplorerSelects() {
  const se = $('selEval');
  ['eval_31','eval_23','eval_15','eval_7'].forEach(ev => {
    const o = document.createElement('option'); o.value = ev; o.textContent = ev; se.appendChild(o);
  });
  const sg = $('selGrid');
  D.matrix.forEach(r => {
    const o = document.createElement('option'); o.value = r.grid; o.textContent = `${r.grid} (${r.kind}, opt=${r.opt})`; sg.appendChild(o);
  });
  se.onchange = syncChainSelect;
  sg.onchange = syncChainSelect;
  $('selChain').onchange = () => {
    const ch = findChain($('selEval').value, +$('selChain').value);
    if (ch) loadChain(ch, 0, null);
  };
}
function syncChainSelect() {
  const ev = $('selEval').value, gid = $('selGrid').value;
  const list = D.chains.filter(c => c.eval === ev && c.grid === gid).sort((a,b)=>a.chain-b.chain);
  const sc = $('selChain'); sc.innerHTML = '';
  list.forEach(c => {
    const o = document.createElement('option'); o.value = c.chain;
    o.textContent = `c${c.chain} · ${c.len0}→${c.finalLen}/${c.opt} (AUC=${c.auc.toFixed(3)}${c.optTurn?`, ★t${c.optTurn}`:''})`;
    sc.appendChild(o);
  });
  if (list.length) loadChain(list[0], 0, null);
}

function openChain(ev, chainIdx, turnIdx, featCase, overrideCompare) {
  const ch = findChain(ev, chainIdx);
  if (!ch) return;
  switchView('explorer');
  $('selEval').value = ev;
  $('selGrid').value = ch.grid;
  const list = D.chains.filter(c => c.eval === ev && c.grid === ch.grid).sort((a,b)=>a.chain-b.chain);
  const sc = $('selChain'); sc.innerHTML = '';
  list.forEach(c => {
    const o = document.createElement('option'); o.value = c.chain;
    o.textContent = `c${c.chain} · ${c.len0}→${c.finalLen}/${c.opt} (AUC=${c.auc.toFixed(3)}${c.optTurn?`, ★t${c.optTurn}`:''})`;
    sc.appendChild(o);
  });
  sc.value = chainIdx;
  loadChain(ch, turnIdx || 0, featCase, overrideCompare);
}

function loadChain(ch, turnIdx, featCase, overrideCompare) {
  curChain = ch;
  curCase = featCase || D.featured.find(f => f.eval_step === ch.eval && f.chain_idx === ch.chain) || null;
  const cmpBtn = $('btnCompare');
  curCompareTarget = overrideCompare || (curCase && curCase.eval_step === ch.eval && curCase.chain_idx === ch.chain ? curCase.compare_with : (curCase ? [curCase.eval_step, curCase.chain_idx] : null));
  if (curCompareTarget && !(curCompareTarget[0] === ch.eval && curCompareTarget[1] === ch.chain)) {
    cmpBtn.hidden = false;
    cmpBtn.textContent = `对比 ${curCompareTarget[0]} c${curCompareTarget[1]}`;
    cmpBtn.onclick = () => openChain(curCompareTarget[0], curCompareTarget[1], 0, curCase, [ch.eval, ch.chain]);
  } else {
    cmpBtn.hidden = true;
  }

  $('chainMeta').innerHTML = `<b>${ch.eval}</b> · ${ch.grid} (${ch.kind}) · c${ch.chain} · 起点 ${ch.len0} → 最终 <b>${ch.finalLen}/${ch.opt}</b> · AUC <b>${ch.auc.toFixed(3)}</b> · sub0 ${ch.sub0}/${ch.nEps} · budget ${ch.bud}/${ch.nEps}`;

  const ban = $('caseBanner');
  if (curCase) {
    ban.hidden = false;
    const isMain = curCase.eval_step === ch.eval && curCase.chain_idx === ch.chain;
    ban.innerHTML = `<b>[${esc(curCase.category)}] ${esc(curCase.title)}</b> ${isMain ? '' : '（当前查看对照链）'}<br>${esc(curCase.summary_zh)}`;
  } else {
    ban.hidden = true;
  }

  const tl = $('timeline'); tl.innerHTML = '';
  const hlSet = new Set(curCase && curCase.eval_step === ch.eval && curCase.chain_idx === ch.chain ? curCase.highlight_turns : []);
  ch.turns.forEach((tt, idx) => {
    const d = document.createElement('div');
    d.className = 'chip' +
      (tt.longer ? ' up' : '') +
      (tt.longer && tt.chainBest === ch.opt ? ' opt' : '') +
      (tt.subs.length === 0 ? ' zero' : '') +
      (hlSet.has(tt.turn) ? ' hl-turn' : '');
    d.innerHTML = `<div class="t">t${tt.turn}${tt.end==='budget'?' ✂':''}</div><div class="v">${tt.chainBest}</div><div class="sub">sub:${tt.subs.length} c:${tt.calls}</div>`;
    d.onclick = () => showTurn(idx);
    tl.appendChild(d);
  });
  showTurn(Math.max(0, Math.min(ch.turns.length - 1, turnIdx || 0)));
}

function showTurn(idx) {
  curTurnIdx = Math.max(0, Math.min(curChain.turns.length - 1, idx));
  const tt = curChain.turns[curTurnIdx];
  document.querySelectorAll('#timeline .chip').forEach((d, k) => d.classList.toggle('sel', k === curTurnIdx));
  curReplayStep = 0;
  const rng = $('repRange');
  rng.max = tt.steps.length;
  rng.value = 0;
  drawGrid(tt, 0);
  drawSubs(tt);
  drawMem(tt);
  drawAct(tt);
}

function boardAtStep(tt, stepCount) {
  const b = new Set(tt.given.map(v => key(v[0], v[1])));
  let lastHit = null;
  for (let i = 0; i < stepCount && i < tt.steps.length; i++) {
    for (const c of tt.steps[i].calls) {
      if (c.eff) {
        const k = key(c.eff[0], c.eff[1]);
        if (c.eff[2] === '*') b.add(k); else b.delete(k);
        lastHit = k;
      }
    }
  }
  return { board: b, lastHit };
}

function drawGrid(tt, stepCount) {
  const walls = new Set(curChain.walls.map(v => key(v[0], v[1])));
  const given = new Set(tt.given.map(v => key(v[0], v[1])));
  const oracle = new Set(curChain.oracle.map(v => key(v[0], v[1])));
  const { board, lastHit } = boardAtStep(tt, stepCount);
  const showDiff = stepCount > 0 || tt.longer;
  const compareBoard = stepCount > 0 ? board : (tt.longer ? new Set(tt.finalBoard.map(v => key(v[0], v[1]))) : given);

  const errs = {};
  tt.subs.forEach((s, idx) => {
    if (!s.valid && s.where) {
      const k = key(s.where[0], s.where[1]);
      (errs[k] = errs[k] || []).push(idx + 1);
    }
  });

  $('gridTitle').innerHTML = `t${tt.turn} 棋盘 <small>起点 ${tt.shown}${tt.longer ? ` → 本轮 ${tt.best}` : ''}（最优 ${curChain.opt}）</small>`;
  $('repLabel').textContent = stepCount === 0 ? (tt.longer ? '本轮起止对比（+新增 / 删去）' : '回合开始状态') : `执行完第 ${stepCount}/${tt.steps.length} 步 ACT`;
  $('repRange').value = stepCount;

  const g = $('grid6'); g.innerHTML = '<div></div>';
  for (let c = 1; c <= 6; c++) g.insertAdjacentHTML('beforeend', `<div class="lab">${c}</div>`);
  const showOpt = $('optTog').checked;
  for (let r = 0; r < 6; r++) {
    g.insertAdjacentHTML('beforeend', `<div class="lab">${r + 1}</div>`);
    for (let c = 0; c < 6; c++) {
      const k = key(r, c), d = document.createElement('div');
      d.className = 'cell'; d.dataset.k = `${r+1},${c+1}`;
      const isS = (r === 5 && c === 0), isG = (r === 0 && c === 5);
      if (walls.has(k)) d.classList.add('wall');
      else if (isS || isG) { d.classList.add('sg'); d.textContent = isS ? 'S' : 'G'; }
      else if (showDiff && compareBoard.has(k) && !given.has(k)) d.classList.add('add');
      else if (given.has(k)) {
        d.classList.add('path');
        if (showDiff && !compareBoard.has(k)) d.classList.add('del');
      }
      if (errs[k] && stepCount === 0) {
        d.classList.add('err-cell');
        d.insertAdjacentHTML('beforeend', `<span class="err">${errs[k].join(',')}</span>`);
      }
      if (stepCount > 0 && lastHit === k) d.classList.add('tog-hit');
      if (showOpt && oracle.has(k) && !isS && !isG) d.insertAdjacentHTML('beforeend', '<span class="opt"></span>');
      d.title = `(${r+1},${c+1})`;
      g.appendChild(d);
    }
  }
  // highlight active ACT step
  document.querySelectorAll('.act-step').forEach((el, i) => el.classList.toggle('active-step', stepCount > 0 && i === stepCount - 1));
}

function drawSubs(tt) {
  const ul = $('subs'); ul.innerHTML = '';
  if (!tt.subs.length) {
    ul.innerHTML = `<li><span class="badge b-bad">0 提交</span>本轮未调用 submit${tt.sub0Cat ? `（归类：<b>${tt.sub0Cat}</b>）` : ''}</li>`;
  } else {
    tt.subs.forEach((s, i) => {
      const li = document.createElement('li');
      if (s.valid) {
        const up = s.length > tt.shown;
        li.innerHTML = `<span class="badge ${up ? 'b-ok' : 'b-same'}">${up ? '变长 +' + (s.length - tt.shown) : '未变长'}</span>第 ${i+1} 次：有效，长度 <b>${s.length}</b>`;
      } else {
        const wh = s.where ? ` @ (${s.where[0]+1},${s.where[1]+1})` : '';
        li.innerHTML = `<span class="badge b-bad">无效</span>第 ${i+1} 次：${esc(REASON[s.reason] || s.reason)}${wh}`;
      }
      ul.appendChild(li);
    });
  }
  $('turnMeta').textContent = `结束：${ENDS[tt.end] || tt.end} · 调用 ${tt.calls} 次 · 上下文 ${(tt.ctx/1000).toFixed(1)}k tok · Thinking ${(tt.totThink/1000).toFixed(1)}k 字符 · WRITE ${tt.wTok} tok (${tt.wFin || '-'})`;
}

// Memory rendering + 6x6 coordinate hallucination detector (false wall AND false free)
function lineClaimKind(raw) {
  const l = raw.toLowerCase();
  const saysWall = (/\bwall(s)?\b|\bblocked\b|\bobstructed\b|#/.test(l)) && !/not a wall|no wall|non-wall|free|open|unblocked|avoid|adjacent|next to|near|around/.test(l);
  const saysFree = (/\bfree\b|\bopen\b|\bnon-wall\b|\bavailable\b|\bclear\b/.test(l)) && !/not free|blocked|wall/.test(l);
  return { saysWall, saysFree };
}
function fmtMemLine(raw, wallsSet, checkHalluc) {
  let s = esc(raw).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '<code>$1</code>');
  const { saysWall, saysFree } = checkHalluc ? lineClaimKind(raw) : { saysWall:false, saysFree:false };
  s = s.replace(/\((\d)\s*,\s*(\d)\)/g, (m, a, b) => {
    const r = +a, c = +b;
    if (r < 1 || r > 6 || c < 1 || c > 6) return m;
    const isSG = (r === 6 && c === 1) || (r === 1 && c === 6);
    const isWall = wallsSet.has(key(r - 1, c - 1));
    let wrong = '';
    if (!isSG && saysWall && !isWall) wrong = '假墙(实为空格)';
    else if (!isSG && saysFree && isWall) wrong = '假空地(实为墙#)';
    return `<span class="co${wrong ? ' wrong' : ''}" data-k="${r},${c}"${wrong ? ` data-err="${wrong}"` : ''}>${m}</span>`;
  });
  return s;
}
function renderMemHtml(text, prevSet, wallsSet, checkHalluc) {
  if (!text) return '<div class="ln note">（空）</div>';
  const out = [];
  for (const raw of text.split('\n')) {
    const t = raw.trim(); if (!t) continue;
    const isNew = prevSet && !prevSet.has(t);
    if (/^#{1,6}\s/.test(t)) {
      out.push(`<h4 class="ln${isNew?' new':''}">${fmtMemLine(t.replace(/^#+\s*/,''), wallsSet, checkHalluc)}</h4>`);
      continue;
    }
    const bul = /^([-*]|\d+\.)\s+/.test(t);
    out.push(`<div class="ln${bul?' bul':''}${isNew?' new':''}">${fmtMemLine(bul ? '• ' + t.replace(/^([-*]|\d+\.)\s+/,'') : t, wallsSet, checkHalluc)}</div>`);
  }
  return out.join('');
}
function drawMem(tt) {
  const wallsSet = new Set(curChain.walls.map(v => key(v[0], v[1])));
  const chk = $('hallucTog').checked;
  const before = tt.memIn || '', after = tt.memOut || '';
  const bset = new Set(before.split('\n').map(s=>s.trim()).filter(Boolean));
  const aset = new Set(after.split('\n').map(s=>s.trim()).filter(Boolean));
  if (memTab === 'after') {
    $('memNote').textContent = `t${tt.turn} 结束后写（给 t${tt.turn+1} 读）· 绿底=新增行 · ${after.length} 字符`;
    $('memBox').innerHTML = renderMemHtml(after, bset.size ? bset : null, wallsSet, chk);
    const rem = before.split('\n').filter(s => s.trim() && !aset.has(s.trim()));
    $('removedBox').hidden = !rem.length;
    $('removedSum').textContent = `本轮删去或改写的旧行（${rem.length}）`;
    $('removedMem').innerHTML = renderMemHtml(rem.join('\n'), null, wallsSet, false);
  } else if (memTab === 'before') {
    $('memNote').textContent = `t${tt.turn} 开始时 ACT 读到的 · ${before.length} 字符`;
    $('memBox').innerHTML = renderMemHtml(before, null, wallsSet, chk);
    $('removedBox').hidden = true;
  } else {
    $('memNote').textContent = `t${tt.turn} Writer 推理草稿`;
    $('memBox').innerHTML = `<div class="think-pre" style="max-height:64vh">${esc(tt.wThink || '（无 Writer 思考文本）')}</div>`;
    $('removedBox').hidden = true;
  }
}

function drawAct(tt) {
  $('actNote').textContent = `${tt.steps.length} 步思考 · ${tt.calls} 次工具调用（点击任意步骤回放棋盘）`;
  const badges = $('actBadges'); badges.innerHTML = '';
  if (tt.firstMemRef) badges.insertAdjacentHTML('beforeend', '<span class="badge b-ok">首块思考引用 Memory</span>');
  else if (tt.anyMemRef) badges.insertAdjacentHTML('beforeend', '<span class="badge b-blue">中后段引用 Memory</span>');
  else if (tt.turn > 1) badges.insertAdjacentHTML('beforeend', '<span class="badge b-same">未显式提及 Memory</span>');
  if (tt.sub0Cat) badges.insertAdjacentHTML('beforeend', `<span class="badge b-bad">零提交归类：${tt.sub0Cat}</span>`);

  const box = $('actList'); box.innerHTML = '';
  tt.steps.forEach((st, idx) => {
    const hasEdit = st.calls.some(c => c.fn === 'toggle' || c.fn === 'submit');
    if (actFilter === 'edits' && !hasEdit) return;
    if (actFilter === 'mem' && !st.memRef) return;
    const hasSub = st.calls.some(c => c.fn === 'submit');
    const div = document.createElement('div');
    div.className = 'act-step' + (hasSub ? ' has-sub' : '');
    const openAttr = (expandAllThink || idx === 0 || hasSub) ? ' open' : '';
    const callsHtml = st.calls.map(c => {
      const argStr = c.args && c.args.row != null ? `<span class="co" data-k="${c.args.row},${c.args.col}">(${c.args.row},${c.args.col})</span>` : esc(JSON.stringify(c.args || {}));
      const fnCls = c.fn === 'submit' ? 'call-fn sub-fn' : 'call-fn';
      return `<div class="call-row"><span class="${fnCls}">${esc(c.fn)}</span> ${c.fn==='submit'||c.fn==='getPath'||c.fn==='printGrid' ? '' : argStr}<div class="call-resp">${esc(c.resp || '')}</div></div>`;
    }).join('');
    const notesHtml = st.notes.map(n => `<div class="call-row" style="color:var(--nudge)">[Env Nudge] ${esc(n)}</div>`).join('');
    div.innerHTML = `
      <div class="act-step-hdr">
        <span><b>Step ${idx + 1}</b> · ${st.calls.map(c=>c.fn).join(', ') || '无工具调用'}${st.cut ? ' <span class="badge b-bad">截断</span>' : ''}</span>
        <span>${st.memRef ? '<span class="badge b-purp">提Memory</span> ' : ''}<span class="note">think ${st.thLen} ch</span></span>
      </div>
      ${st.th ? `<details${openAttr}><summary>思考内容（${st.thLen} 字符）</summary><div class="think-pre">${esc(st.th)}</div></details>` : ''}
      ${callsHtml}${notesHtml}
    `;
    div.onclick = e => {
      if (e.target.closest('summary')) return;
      curReplayStep = idx + 1;
      drawGrid(tt, curReplayStep);
    };
    box.appendChild(div);
  });
}

// Replay & toggles
$('repRange').oninput = e => { curReplayStep = +e.target.value; drawGrid(curChain.turns[curTurnIdx], curReplayStep); };
$('repPrev').onclick = () => { if (!curChain) return; curReplayStep = Math.max(0, curReplayStep - 1); drawGrid(curChain.turns[curTurnIdx], curReplayStep); };
$('repNext').onclick = () => { if (!curChain) return; curReplayStep = Math.min(curChain.turns[curTurnIdx].steps.length, curReplayStep + 1); drawGrid(curChain.turns[curTurnIdx], curReplayStep); };
$('repReset').onclick = () => { if (!curChain) return; curReplayStep = 0; drawGrid(curChain.turns[curTurnIdx], 0); };
$('optTog').onchange = () => { if (curChain) drawGrid(curChain.turns[curTurnIdx], curReplayStep); };
$('hallucTog').onchange = () => { if (curChain) drawMem(curChain.turns[curTurnIdx]); };
$('memTabs').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  memTab = b.dataset.k;
  document.querySelectorAll('#memTabs button').forEach(x => x.classList.toggle('on', x === b));
  if (curChain) drawMem(curChain.turns[curTurnIdx]);
};
$('actFilters').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.f === 'toggleThink') {
    expandAllThink = !expandAllThink;
    b.textContent = expandAllThink ? '折叠思考' : '展开全部思考';
    b.classList.toggle('on', expandAllThink);
    if (curChain) drawAct(curChain.turns[curTurnIdx]);
    return;
  }
  actFilter = b.dataset.f;
  document.querySelectorAll('#actFilters button[data-f]:not(#btnExpandThink)').forEach(x => x.classList.toggle('on', x === b));
  if (curChain) drawAct(curChain.turns[curTurnIdx]);
};

// Hover coordinate -> highlight cell on 6x6 grid + ground-truth tooltip
document.addEventListener('mouseover', e => {
  const co = e.target.closest('.co'); const tip = $('tip');
  document.querySelectorAll('.cell.hl').forEach(x => x.classList.remove('hl'));
  if (!co || !curChain) { tip.hidden = true; return; }
  const cell = document.querySelector(`.cell[data-k="${co.dataset.k}"]`);
  if (cell) {
    cell.classList.add('hl');
    const [r, c] = co.dataset.k.split(',').map(Number);
    const walls = new Set(curChain.walls.map(v => key(v[0], v[1])));
    const { board } = boardAtStep(curChain.turns[curTurnIdx], curReplayStep);
    const k = key(r - 1, c - 1);
    const what = walls.has(k) ? '墙 #' : (r===6&&c===1) ? '起点 S' : (r===1&&c===6) ? '终点 G' : board.has(k) ? '当前路径 *' : '空格 .';
    const err = co.dataset.err ? ` · ⚠ ${co.dataset.err}` : '';
    tip.textContent = `(${r},${c})：${what}${err}`;
    tip.hidden = false;
  }
});
document.addEventListener('mousemove', e => { const tip = $('tip'); tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; });
document.addEventListener('keydown', e => {
  if (!curChain || e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (!$('v-explorer').classList.contains('on')) return;
  if (e.key === 'ArrowRight') showTurn(curTurnIdx + 1);
  if (e.key === 'ArrowLeft') showTurn(curTurnIdx - 1);
});

// Boot
loadData().then(data => {
  D = data;
  renderCases();
  renderMatrix();
  initExplorerSelects();
  openChain('eval_31', 29, 1, D.featured[0]);
  switchView('cases');
}).catch(err => {
  document.body.innerHTML = '<pre style="padding:20px;color:red">Viewer data load failed: ' + err + '</pre>';
});
</script>
</body>
</html>
"""


def main():
    payload = load_all()
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    data_gz_b64 = base64.b64encode(gzip.compress(data_json, compresslevel=6)).decode("ascii")
    findings = FINDINGS_HTML.replace("__MEMORY_FINDINGS__", MEMORY_FINDINGS_DEFAULT)
    html = HTML_TEMPLATE.replace("__FINDINGS_HTML__", findings).replace("__DATA_GZ__", data_gz_b64)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html)/1e6:.2f} MB gzipped HTML from {len(data_json)/1e6:.2f} MB JSON, {len(payload['chains'])} chains)")


if __name__ == "__main__":
    main()
