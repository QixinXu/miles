# 第三个 setting 替代 benchmark 调研（2026-12-03）

**要找的 benchmark**：同一道题 / 同一个环境实例反复做约 8 次，episode 之间写 memory；memory 要把经验沉淀成通用知识（规则、流程、坑），而不是记录做过什么；每个 episode 的交互简单、纯文本、动作种类少；要给 4B–9B 小模型做 RL。不要求是代码（setting 1 是 Alchemy，setting 2 是 codebase adaptation）。

**说明**
- 下面是 sub agent 调研报告的原文，没有删改，也没有做汇总。
- 第二轮按"近两年、高引用、不限代码"的要求重做。第一轮偏代码、文献偏老，放在附录。
- 引用数是 agent 用 Semantic Scholar API 在 2026-12-03 查的。报告里的数字我没有逐条复核，报告自己标了"未核实"的地方要特别注意。


---

# 第二轮 A：近两年从经验学习 / 自我进化 agent 的工作与 benchmark

## 结论

- 没有哪个现成基准能同时满足 setting 3 的五个条件：同一任务重复约 8 回合、纯文本且动作类型少、记忆要沉淀为通用知识、4–9B 小模型有提升余量、能离线跑。
- 概念上最贴近的是 **Learn2Play Bench**（2026-10）：规则隐藏，提供合法动作列表，设有"固定实例"和"实例重洗、规则不变"两种条件。但它的代码仓库目前受限，论文也很新。
- 最稳妥、能落地的两个是 **ScienceWorld**（按 CLIN 的"同任务重复试验"协议）和 **Jericho J-TTL**（来自 EvoTest）。
- 最适合小模型 RL 的是 ERL / LaMer 用的隐藏规则网格游戏（Sokoban、FrozenLake、MineSweeper），缺点是可学的知识量小。
- 主流自进化工作（ACE、ReasoningBank、AWM、DC、TF-GRPO、Memento）几乎都在"不同任务组成的流"上评测，不是同一任务反复做。

引用数一律取自 Semantic Scholar API，查询日期 2026-12-03，下文记作 "S2"。

## 一、方法类工作：在哪评测、记忆里实际装了什么

**ACE**（arXiv:2510.04618，2025-10-06，S2 633，ICLR 2026）
- 评测：AppWorld、FiNER、Formula。有两种模式：离线是在训练集上多 epoch 学，在线是测试流逐题更新。AppWorld 的任务彼此不同。
- 模型与代码：用 DeepSeek-V3.1，不做训练。代码在 github.com/ace-agent/ace。
- 记忆内容：我直接看了官方仓库里的在线 playbook（github.com/ace-agent/ace-appworld 下的 experiments/playbooks/appworld_online_trained_playbook.txt），共约 359 条、130KB。通用规则和任务专用流程混在一起，例如：
  - 通用规则："[cms-00021] … never remove by song_id directly - the remove_song_from_queue API requires position parameter"
  - 通用规则："[shr-00072] For paginated API calls, always use the maximum available page_limit…"
  - 任务流程："For Spotify queue reset tasks: follow this sequence - (1)…"
- 泛化证据：从 train 学到的 playbook 用到 test 上，agent 任务提升 +10.6%。

**ReasoningBank**（2509.25140，2025-09-29，S2 381）
- 评测：WebArena（684 题）、Mind2Web、SWE-Bench-Verified，题目单次流过。
- 记忆格式：每条为 {title, description, content}，每条轨迹最多抽 3 条。正文没有可直接引用的原文示例。
- 泛化证据：Mind2Web 的 cross-domain 划分有提升。
- 模型：主要用 Gemini-2.5 和 Claude-3.7。附录里 Gemma-3-12B 在 Shopping 子集上从 17.1 升到 24.1。
- 代码：github.com/google-research/reasoning-bank。

**AWM**（2409.07429，2024-09，S2 543）
- 在 WebArena 和 Mind2Web 上归纳可复用的 workflow。
- 在线模式下，train 与 test 差距越大，相对基线的增益越大（从 8.9 点升到 14.0 点）。

**Dynamic Cheatsheet**（2504.07952，2025-04，S2 224）
- 评测：AIME、GPQA、Game of 24、方程配平，都是独立题目流。
- 记忆主要是策略加"previously validated code"。GPT-4o 在 Game of 24 上从 10% 到 99%，靠的是复用一段 Python 解法。

**Training-Free GRPO**（2510.08191，2025-10，S2 71）
- 在 100 道 DAPO 题上学 3 个 epoch，测 AIME 和 WebWalkerQA。
- 经验条目原文示例："validate solutions lie within bounded regions or segments, not on extensions"。
- 主模型 DeepSeek-V3.1-Terminus，另测了 Qwen3-32B。

**Memento**（2508.16153，2025-08，S2 127）
- v1 的标题叫 AgentFly，后来改名。
- 评测 GAIA 和 DeepResearcher。记忆是存轨迹的 case bank，训练的是"选哪个 case"的策略，LLM 本身不训。

**MemRL**（2601.03192，2026-01，S2 152）
- LLM 冻结，只对记忆学 Q 值。
- 评测 HLE、BigCodeBench、ALFWorld、LifelongAgentBench。代码在 github.com/MemTensor/MemRL。

**SkillRL**（2602.08234，2026-02，S2 358）
- 用 Qwen2.5-7B 加 GRPO。
- 技能原文示例："If the last 3–5 actions do not change the state, switch to an untried search branch"。
- ALFWorld 做到 89.9%（纯 GRPO 为 77.6%），说明 ALFWorld 对 7B 级 RL 已接近饱和。

**Mem-α**（2509.25911，S2 49）
- 用 Qwen3-4B 加 GRPO 训练"怎么构建记忆"，评测 MemoryAgentBench。
- 任务是对分块长文本做问答，不是交互式 agent 任务。

**MemGen**（2509.24704，S2 124）：记忆是潜在 token，不是文本，不适用。

**Early Experience**（2510.08558，S2 84）
- 8 个环境：ALFWorld、ScienceWorld、WebShop、TravelPlanner、BFCLv3、τ-bench、SearchQA、WebArena-Lite。
- 模型为 Llama-3.2-3B、Qwen-2.5-7B、Llama-3.1-8B。学到的东西用 SFT 写进权重，不是文本记忆。

### 真正"同一任务反复做"的工作

**EvoTest / J-TTL**（2510.13220，2025-10，S2 44，ICLR 2026）
- 协议：同一个 Jericho 游戏重置后连玩 K=50 回合，每回合最多 110 步。共 6 款游戏，指标是归一化 AUC。
- Evolver 写入的内容有两类：
  - 通用规则，例如"always examine objects before taking them"。
  - 实例特定记录，例如 (state_hash, action) 到分数变化的表，以及"In this exact situation before, the action 'unlock door with key' worked well"这类提示。
- 基线包含 qwen3-32b 上的在线 GRPO。代码在 github.com/yf-he/EvoTest。

**LaMer**（2512.16848，2025-12，S2 27，ICLR 2026）
- 环境：Sokoban、MineSweeper、WebShop。从同一初始状态重试，每个 trial 3 回合。
- 用 Qwen3-4B 做跨回合 meta-RL。
- 消融中"只保留反思"好于"轨迹加反思"，MineSweeper 上是 80.5 对 74.4。
- 代码：github.com/mlbio-epfl/LaMer。

**ERL**（2602.13949，2026-02，S2 18）
- 环境：FrozenLake 和 Sokoban，不告诉规则，符号也抽象化，只有 4 个动作、8 步预算。
- 反思被要求写成一份"Master Rulebook"（游戏规则加策略）。
- Qwen3-4B 在 Sokoban 上从 0.06 升到 0.87。没有找到代码。

**CLIN**（2310.10134，2023-10，S2 117）
- 比偏好的时间范围早，但它的协议与 setting 3 最接近：ScienceWorld 上同一任务、同一环境最多试 5 次。
- 记忆是因果抽象，原文示例："Moving the round green pea seed to flower pot 2 SHOULD BE NECESSARY to grow the pea plants"。
- 比 Reflexion 高 23 分。换环境、换任务的零样本提升分别是 +4 和 +13。

## 二、和 setting 3 相关的几点观察

1. **完全重复同一实例时，记忆容易变成攻略或日志。** EvoTest 的状态-动作表就是例子。Learn2Play 的"重洗"条件保持规则不变、只换实例，并报告学习斜率随之下降，可以用来区分"记住了攻略"和"学会了规则"。
2. **"把经验总结成规则"并不一定更好。**
   - Learn2Play：在 Kimi K3 上，保留原始历史在四项指标上都最好。
   - SkillsBench（2602.12670，S2 404）：自己生成的技能"negligible or negative"。
   - SkillLearnBench（2604.20087，S2 73）：只靠自我反馈会出现"recursive drift"。
   - 反例是 LaMer：只保留反思反而更好。
3. **Evo-Memory**（2511.20857，S2 165）发现，记忆带来的增益与数据集内任务相似度相关，r=0.717。

## 三、基准对比

| 基准（来源） | 日期 / S2 | 同一任务重复？ | 交互方式 | 规模 | 4–9B 余量 | 离线 / 开源 | 适配度 |
|---|---|---|---|---|---|---|---|
| Learn2Play (2610.08215) | 2026-10 / 3 | 是。10 款固定实例，10 款重洗；每次 5 或 10 回合 | 从枚举的合法动作中选 | 20 款游戏，每款 3 个 trial | 未知，只测了前沿模型；人类最佳 84.3，模型最佳 80.1 | 仓库"access currently restricted"[项目页](https://liushiliushi.github.io/learn2play-bench-website/) | 高（与 Alchemy 有重叠） |
| ScienceWorld，按 CLIN 协议 (2203.07540) | 2022 / 458 | 是，最多 5 次 | 模板化文本命令（模板数未核实） | 30 类任务，7207 个变体 | 大 | `pip install scienceworld`，需 Java，Apache-2.0 ([GitHub](https://github.com/allenai/ScienceWorld)) | 高 |
| J-TTL / Jericho (2510.13220) | 2025-10 / 44 | 是，K=50 | 自由文本命令 | 6 款游戏 | Zork1 前沿模型 AUC 也只有 0.14 | 代码公开，frotz 本地运行 | 中高 |
| Sokoban / FrozenLake / MineSweeper（ERL / LaMer） | 2025-12 至 2026-02 | 是，3 回合左右 | 4 个动作 | 程序生成，不限量 | 已有 4B RL 结果 | LaMer 有代码，ERL 未见代码 | 中，知识量小 |
| AgentOdyssey (2606.24893) | 2026-05 / 5 | 否，一局连续 500 步，不重置 | 带参数的动词 | 生成器不限量 | 有 Qwen3-4B 的 PPO/SFT 结果 | PyPI 包 | 中，带世界知识问答探针 |
| ALFWorld (2010.03768) | 2020 / 1653 | 可做（Reflexion 式） | 约 10 类动作 | 134 局测试 | 小，7B 已到约 90% | 公开 | 中低 |
| Evo-Memory (2511.20857) | 2025-11 / 165 | 否，同数据集不同实例 | 多种 | 9 个数据集 | 只测了闭源模型 | 代码"will release"，未确认 | 低 |
| AppWorld (2407.18901) | 2024 / 592 | 否 | 写 Python 调 API | 9 个 app | 太难 | 本地可跑 | 低 |
| MemoryAgentBench (2507.05257) / EvaLearn (2506.02672) | 2025 / 353 和 15 | 否，非交互 | 问答 | 648 题等 | — | 公开 | 低 |
| LifelongAgentBench (2505.11942) | 2025-05 / 87 | 否，DB/OS/KG 不同任务 | SQL / Bash | 22+29 个技能 | — | GitHub 公开 | 低 |
| ARC-AGI-3 (2603.24621) | 2026-03 / 48 | 关卡制 | 视觉网格，非文本 | 135 个环境，公开 25 | 前沿模型低于 1% | 部分公开 | 排除 |

## 四、排序短名单

1. **Learn2Play Bench**
   - 理由：隐藏的、反直觉的规则；合法动作直接枚举；有 Learning Gain / Slope 指标和人类基线；"重洗"条件可以直接检验记忆是不是通用知识。
   - 风险：代码目前不能访问；S2 只有 3 次引用；只测过前沿模型；"学隐藏规则"这一点和 setting 1（Alchemy）重叠较多。
2. **ScienceWorld（CLIN 协议）**
   - 理由：引用多，可离线；CLIN 已证明记忆会自然长成"X 是 Y 的必要条件"这类因果、流程知识；小模型提升空间大。
   - 风险：动作模板偏多，回合长；协议是 2023 年的老设定，需要自己固定成每序列约 8 回合。
3. **J-TTL（Jericho）**
   - 理由：协议几乎和 setting 3 一模一样，是 ICLR 2026 论文，代码公开，已有在线 GRPO 作对照。
   - 风险：动作是自由文本；记忆容易写成攻略（EvoTest 的状态表就是证据）；Zork 的攻略可能已在预训练语料里；只有 6 款游戏；小模型起点很低。
4. **隐藏规则网格游戏（ERL / LaMer）**
   - 理由：交互最简单，已有 4B 模型 RL 跑通的先例，可以无限生成。
   - 风险：规则一两个回合就学完，撑不起 8 回合的积累；同一盘面重复时容易记成具体位置（比如 MineSweeper 的雷在哪）；它们是训练环境，不是公认的基准。
5. **备选：AgentOdyssey**
   - 理由：规则和配方由生成器全新生成，带世界知识问答探针，有 Qwen3-4B 结果。
   - 风险：不分回合（一局连续 500 步），动作复杂。

## 五、未核实

- ScienceWorld 的动作模板数量（我印象约 25 个）。
- LifelongAgentBench 的总任务数。
- ACE / ReasoningBank 论文图中的原文示例：未核实，上文引用的 ACE 条目取自其 GitHub 仓库。
- Evo-Memory 是否已放出代码。
- EvoMemBench（2605.18421，S2 23）具体用了哪些环境。
- Learn2Play 每步的合法动作数量。
- 多篇论文的 v1 与 v2 数字不一致（LaMer、SkillsBench），上文用的是 HTML 版本。
- TextQuests（2507.23701）只有一次长会话，不分回合；Epoch AI 审查发现其 22.6% 的 checkpoint 有误（[epoch.ai/benchmarks/textquests/review](https://epoch.ai/benchmarks/textquests/review)）。因此未列入短名单。

---

# 第二轮 B：非代码、可反复玩同一实例的环境

## 先说结论
最贴合 Setting 3（同一实例重复约 8 回合、纯文本、动作少、记忆要沉淀成通用知识而不是操作日志）的依次是：**ScienceWorld、TextWorld Cooking、Learn2Play Bench**。备选是 J-TTL（Jericho）和 Crafter 文本版。纯规则归纳类游戏（Eleusis、Zendo、Mastermind）以及 DiscoveryWorld 都和 Alchemy 太像。ARC-AGI-3 太依赖视觉。AppWorld 和 OSWorld 不符合要求（前者要写代码，后者是多模态）。

说明：引用数来自 Semantic Scholar（S2）API，**2026-12-03 查询**。S2 对新论文和多版本论文可能偏低（TextArena 只有 12，我怀疑漏计）。凡标"未核实"的，我都没能在原始来源里确认。

## 对比表

| 基准 | 发布 / S2引用 | 回合与动作 | 计分 | 实例量 | 同实例重复的证据 | 小模型（≤9B）余量 | 许可 / 离线 | 与 Alchemy 相似度 |
|---|---|---|---|---|---|---|---|---|
| **ScienceWorld** (arXiv 2203.07540) | 2022-03 / 458 | 文本命令，25 个动作模板 | 子目标累加，归一化到 0–1，分级 | 30 个任务，约 7,200 个变体，官方按 50/25/25 切分 train/dev/test | CLIN 在同一变体上重试 5 次，GPT-4 平均分 48.6→62.2；记忆是"X SHOULD BE NECESSARY to Y"这类因果抽象 (2310.10134) | TALES（100 步上限）：Qwen2.5-7B 12.6，Llama-3.1-8B 15.7 (2504.14128) | Apache-2.0，需要 Java，可离线 | 低 |
| **TextWorld Cooking** (1806.11532) | 2018-06 / 565 | 约 20 类命令（BALROG 2411.13543） | 收集食材、处理食材、做饭各得分，分级；食材烧焦即失败（源码 `cooking.py` 中 burned 设为 fail_events） | 程序生成，数量不限；食材按 train/valid/test 划分；难度参数有 `--go 1/6/9/12`、`--open`、`--cook`、`--cut`、`--drop` ([文档](https://textworld.readthedocs.io/en/1.5.0/textworld.challenges.cooking.html)) | 没找到专门做同实例重复的研究 | BALROG 的 TextWorld 三游戏均值：Llama-3.1-8B 6.1%；TALES 的 TextWorld：Qwen2.5-7B 27.7 | MIT（LICENSE.txt） | 低 |
| **J-TTL / EvoTest** (2510.13220，ICLR'26) | 2025-10 / 44 | Jericho 解析器，自由文本命令 | 游戏分数，按 AUC 统计 | 6 款 Jericho 游戏 | 同一游戏连续 50 回合，每回合 110 步。EvoTest 的 AUC 为 0.47–0.50，GRPO（Qwen3-32B）为 0.30 | 没测小模型 | 代码 MIT；Jericho 本身 GPL-2.0；游戏 ROM 来源与版权未核实 | 低 |
| **Learn2Play** (2610.08215) | 2026-10 / 3 | 每回合列出当前合法动作，从中选一个 | 归一化 0–100，分级；另有学习增益和学习斜率指标 | 20 个模板：10 个固定实例，10 个每回合换实例；评测时每个模板只用 1 个种子 | 本身就是同实例重复协议，每局 5 或 10 回合。Opus 5.5 的学习增益为 +23.0；论文结论是保留完整记录优于提炼成规则 | 没测 ≤9B 模型 | 项目页显示代码仓库访问受限 ([站点](https://liushiliushi.github.io/learn2play-bench-website/)) | **高**（多款是配方、反应类游戏） |
| Crafter 文本版（BALROG；Crafter 2109.06780） | 2024-11 / 191；2021-09 / 271 | 17 个动作 | 22 项成就的解锁比例，分级 | 按种子生成世界，数量不限 | 未找到 | Llama-3.1-8B 25.5%，GPT-4o 33.1% | 两者均为 MIT | 中低；观测是空间方位的文字描述 |
| ALFWorld (2010.03768) | 2020-10 / 1653 | 约 10 类命令（具体数目未核实） | 二值 | 134 个 unseen 评测环境（训练集规模未核实） | Reflexion 在 134 个环境上重复试验，完成 130 个 (2303.11366) | 接近饱和：GiGPO 用 Qwen2.5-7B 达 75.2% (2505.10978)；LaMer 用 Qwen3-4B，分布内类别 90–100% (2512.16848) | MIT | 低；但能学到的知识主要是物体放在哪 |
| Baba Is AI（BALROG 文本封装；2407.13729） | 2024-07 / 17 | 5 个动作 | 二值 | 40 个谜题，每个 5 个种子 | 原论文没研究重复游玩 | Llama-3.1-8B 18.3% | MIT | 中；规则本身可见，主要考网格空间推理 |
| TextQuests (2507.23701) | 2025-07 / 13 | 解析器命令，另有 `restore` | 进度百分比（分级）+ harm 分 | 25 款 Infocom 游戏 | 只有存档/读档，不是多回合协议 | Llama 4 Scout 进度 4.8% | 论文 CC BY；Infocom 游戏版权未核实 | 低 |
| TALES (2504.14128) | 2025-04 / 15 | 各框架不同 | 归一化 0–100 | 122 款游戏（Jericho 54、ScienceWorld 30、TextWorldExpress 16 等） | 无（没有记忆基线） | Qwen2.5-7B 平均 11.7 | MIT (tale-suite) | 只是聚合器 |
| AgentOdyssey (2606.24893，NeurIPS'26) | 2026-05 / 5 | 带参数的动作，约 20 类动作规则 | 主线阶段完成数（分级）+ 世界知识问答 | 用 LLM 程序合成生成游戏，论文评测 6 款 | 单次连续运行，不可重置，500 步；不是重复回合 | Qwen3-4B 很差（Mark 游戏 0/17） | Apache-2.0 | 低到中 |
| DiscoveryWorld (2406.06769) | 2024-06 / 147 | 14 个动作，另有 2 个传送 | 完成（二值）+ 过程分 + 知识分 | 120 个（8 主题 × 3 难度 × 5 种子），种子确定性生成 | 论文不做跨回合 | GPT-4o（ReAct）easy 难度 38%；没测小模型 | Apache-2.0 | 中到高 |
| TextArena 单人游戏 (2504.11442) | 2025-04 / 12（S2 可能偏低） | 规则直接写在提示里 | 大多二值 | 28 款单人游戏，按种子生成 | LaMer 用 Qwen3-4B 跑 3 回合：Sokoban 42.4→55.9，MineSweeper 44.1→74.4 | 有余量 | MIT | 中（Mastermind 一类就是 Alchemy 式） |
| τ²-bench (2506.07982；τ-bench 2406.12045) | 2025-06 / 840；2024-06 / 1947 | 工具调用 + LLM 模拟用户 | 二值，pass^k | 每个领域 50 个冻结任务 | pass^k 衡量的是一致性，不是提升 | — | MIT，有 gym 接口 | 低，但交互不简单 |
| ARC-AGI-3 (2603.24621) | 2026-03 / 48 | RESET + ACTION1–7，其中 ACTION6 要给 x,y 坐标 | 相对人类的动作效率 | "数百个"环境 | 跨关卡学机制正是它的设计目标 | 发布时前沿模型低于 1% | 官方没有文本接口 | 中；纯视觉 |

## 各项补充

**ScienceWorld**
- 证据最扎实。CLIN 在同一实例上重试，记忆写成因果抽象，正好是"经验变成通用知识"的形态 (2310.10134)。
- 2025 年的 Evo-Memory 仍把它和 ALFWorld、BabyAI、PDDL 一起作为环境 (2511.20857，S2 165)。
- 风险一：25 个动作模板偏多，但都是统一的文本命令，不是不同工具。
- 风险二：CLIN 的部分记忆依赖具体位置，例如"去 greenhouse 才能找到豌豆种子"。同实例重复会诱导这类偏日志的记忆。
- 风险三：回合较长。

**TextWorld Cooking**
- 有真正的机制和副作用：要用刀切、有多种烹饪方式和厨具、烧焦即失败。依据是源码中的 fried/roasted/grilled、stove/oven/BBQ，以及 burned 被设为 fail_events ([源码](https://github.com/microsoft/TextWorld/blob/main/textworld/challenges/tw_cooking/cooking.py))。具体哪种厨具对应哪种做法是我从源码推断的，未核实。
- 难度参数可以直接用来设"更难目标"。
- 有小模型多轮 RL 的先例：Qwen2.5-1.5B/7B 做 PPO，并且观察到由易到难的泛化 (2510.01132)。
- 风险：菜谱每回合都能在游戏里读到；常识先验强，强模型会接近满分；没有同实例重复的公开数据。

**J-TTL**
- 协议上和 Setting 3 最接近（50 回合、有 GRPO 基线）。
- 但 EvoTest 存的是"成功/失败的状态-动作表"，正是要避免的走法日志。Jericho 游戏的知识也大多是该游戏谜题专属的解法。

**Learn2Play**
- 是专门为"玩中学隐藏规则"设计的新游戏，规则新颖、反直觉，能削弱预训练先验。
- 它报告换实例时学习斜率下降（Opus 5：4.10→3.51）。
- 也报告压缩成规则会过度泛化（例如把没试过的组合直接排除）。这一点和"沉淀通用知识"的目标直接相关，值得注意。

**τ²-bench**
- 业务规则写在系统提示里，用户由 LLM 模拟，因此结果非确定。
- airline 领域的标准答案有错，DAEDALUS 因此把它排除了 (2610.08048)。
- 不满足"简单、动作少"。

**其余排除项**
- AutumnBench：43 个网格环境，视觉 (2510.19788)。
- 规则归纳类：HERO'S JOURNEY (2606.02556)、ZendoWorld（视觉，2607.08233）、[Eleusis HF Space](https://huggingface-eleusis-benchmark.hf.space/)（发布日期未核实）。都与 Alchemy 同质。
- Experience-Sensitive Game Learning：棋类，规则已知 (2608.07490)。
- 记忆类基准 MemoryArena (2602.16313，S2 111) 和 EvoMemBench (2605.18421)：跨任务记忆，不是学同一个环境的机制。
- AppWorld：写代码 (2407.18901)。
- OSWorld：多模态 (2404.07972)。

## 排名候选

1. **ScienceWorld**
   - 理由：有同实例重复带来提升、并且记忆是因果知识的直接证据；分级计分；实例多、有官方切分，够训练加留出；小模型余量大；Apache 许可，可离线。
   - 风险：动作模板 25 个；回合长；记忆可能退化成位置日志。可以只选一部分任务族来降复杂度。
2. **TextWorld Cooking**
   - 理由：交互最简单；机制、副作用、陷阱都明确（刀具、厨具、烧焦）；能无限生成；难度可调；有小模型 RL 先例；MIT。
   - 风险：机制一部分来自常识；强模型会饱和；没有公开的重复游玩证据，需要自己先验证。
3. **Learn2Play Bench**
   - 理由：协议几乎就是 Setting 3；菜单式动作便于归因失败；规则新颖，避开先验。
   - 风险：代码访问受限；不少游戏与 Alchemy 同质（可以只挑 Dungeon、Catnip 这类非配方游戏）；没有小模型数据；引用很少（S2 3）。
4. **J-TTL（Jericho）**
   - 理由：协议完全一致，有 RL 基线。
   - 风险：知识是谜题专属的；自由文本动作空间；ROM 版权；记忆容易变成走法表。
5. **Crafter 文本版（BALROG）**
   - 理由：有科技树和生存机制；成就分级；Llama-8B 只有 25%，余量明显。
   - 风险：17 个动作；观测偏空间描述；有 Minecraft 先验。

我没有写任何文件。

---

# 第二轮 C：同一任务跨 episode 学习的新工作

## 结论

- 和 setting 3 最像的现成设定有两个：一个是 **J-TTL**，同一局 Jericho 游戏连打 50 次；另一个是 **Learn2Play**，隐藏规则的文字游戏，每个游戏 5 或 10 次。问题是这两者都只评测了前沿模型，实例很少，没法拿来给小模型做 RL 训练。
- 用 RL 训跨 episode 学习的工作（LaMer、Orbit、ERL、RetroAgent、PivoARL）几乎都只用 **2–3 个 episode**，基座是 Qwen3-4B/8B 或 Llama3.1-8B。用 4–9B 模型做 RL、每个序列约 8 个 episode，目前没有人做过。Orbit 明确说它停在 T=3 是因为 32k 上下文装不下。
- 论文里给出了原文的跨 episode 文本，大多是**针对具体实例的记录**。例如 Orbit："Previously, I went up again from here… explore right instead"；PivoARL："revealing (4, 1) which turned out to be a mine"。偏通用的知识只出现在记忆系统类工作里（CLIN、HExA、RetroAgent，以及 EvoTest 的 "Actions to Avoid"）。LaMer 和 ERL 没有给文本示例。
- 有两项反证要注意：Learn2Play 发现保留原始历史比做摘要更好（Kimi K3 上 Memory 的 LG 是 +16.9，EvoTest 只有 +1.8）；EvoMemBench 也发现长上下文基线很有竞争力。但 LaMer 的消融里，只保留 reflection 的效果最好（Sokoban 56.4、MineSweeper 80.5，只保留轨迹分别是 34.8、69.5）。

**选环境最关键的一点**：如果每个 episode 都重置成同一个实例，记一份走法日志就够用了。只有当实例被重洗、规则保持不变时（如 Learn2Play 的 re-shuffled 游戏、CLIN 的 Gen-Env），记忆才必须写成通用知识。这是可以在 benchmark 层面直接选择的属性。

引用数全部来自 Semantic Scholar，2026-12-03 用 API 查询。这一领域 2025–2026 的工作引用普遍低于 50，只有 Evo-Memory 是例外（165）。

## 对比表

| 工作（arXiv / 日期 / 引用） | 环境 | 每任务 episode 数 | 跨 episode 携带什么 | 文本性质（原文示例） | 小模型结果 | 迁移 | 代码 |
|---|---|---|---|---|---|---|---|
| **LaMer** 2512.16848 / 2025-12 / ICLR'26 / 27 | Sokoban 6×6 2 箱；MineSweeper 6×6 3 雷；WebShop；ALFWorld | 训练 N=3，测试 pass@1–3 | 轨迹 + `<remark>` 反思 | 无文本示例（图 6 是图片，**未核实**） | Qwen3-4B pass@3：Sokoban 55.9 vs GiGPO 44.1；MS 74.4 vs 55.1；WebShop 89.1 vs 75.2（零样本 pass@1 为 6.8/4.5/1.4）。Llama3.1-8B：Sokoban 20.3 vs 6.3 | 更难的盘面领先约 10 / 5 点；ALFWorld OOD Cool 81.0 vs RL 58.1 | github.com/mlbio-epfl/LaMer |
| **Orbit** 2602.04089 / 2026-02 / 9 | 训练：RPS、MineSweeper、Hangman、Wordle、Blackjack（各 512 实例）；测试：Maze、Mastermind（各 256，训练未见） | T=3 | 完整的跨 episode 历史，不用反思模块 | 实例特定（见上） | Qwen3-8B 第 3 局：Maze 0.22→0.55（RL 0.45）；Mastermind 0.27→0.59（RL 0.21）。4B→14B 单调提升 | 只测训练未见的环境 | github.com/XiaofengLin7/ORBIT |
| **ERL** 2602.13949 / 2026-02 / 18 | FrozenLake、Sokoban（各 1 万训练 / 100 测试）、HotpotQA | 2 次尝试 | 反思写进 system prompt 记忆，**只在训练期使用** | 提示词要求 "universal, strategic truths"，文中无示例 | Qwen3-4B：Sokoban 0.06→0.87，FrozenLake 0.86→0.94。Olmo-3-7B：Sokoban 0.04→0.20 | 未测 | 没找到链接（**未核实**） |
| **R3L** 2601.03715 / 2026-01 / 14 | ALFWorld、WebShop、ScienceWorld、数学 | 基础轨迹 + 从 pivot 重试 | 结构化诊断，蒸馏时去掉 | 无示例 | Qwen2.5-1.5B ALFWorld 0.928 vs GRPO 0.720；Qwen3-4B 0.962 vs 0.912；Llama-3.2-3B 反而低于 GRPO | DAPO 测试集 | github.com/shiweijiezero/R3L |
| **Reflect-Retry-Reward** 2505.24726 / 2025-05 / 40 | Countdown、APIGen | 1 次重试 | 只携带反思，只奖励反思 token | 通用提示词，无示例 | Qwen2.5-1.5B Countdown 首/次：6.0/10.2→34.9/45.0；Qwen2-1.5B APIGen 32.6→52.9 | 列为未来工作 | 未声明发布 |
| **RetroAgent** 2603.08561 / 2026-03 / 22 | ALFWorld、WebShop、Sokoban、MineSweeper | Discovery@1–3 | 检索式“教训”记忆 | 半通用："The search terms used did not match the available products…" | Qwen2.5-7B ALFWorld 95.6 / WebShop 82.3（GiGPO 90.8/72.8） | 未见房间；更难的 MineSweeper | github.com/zhangxy-2019/RetroAgent |
| **PivoARL** 2607.03702 / 2026-07 / 8 | MineSweeper、WebShop、ALFWorld、检索 QA | 训练 N=3 | 正确前缀 + pivot 轮 + remark | 实例特定（见上） | Qwen3-4B MineSweeper Suc@3：78.1 vs LaMer 61.5 vs GiGPO 48.4 | QA 分布外 | github.com/yuki-younai/PivoARL |
| **EvoTest / J-TTL** 2510.13220 / 2025-10 / ICLR'26 / 44 | 6 个 Jericho 游戏（Detective、Library、Zork1/3、Balances、Temple） | **K=50**，每局 110 步，从同一初始状态开始 | 整套配置：prompt、记忆、超参、工具 | 混合：state-action 记录 + "Actions to Avoid" | 只用前沿模型做 actor；Qwen3-32B 在线 GRPO 的 AUC 0.30，EvoTest 0.47 | 无 | github.com/yf-he/EvoTest |
| **Learn2Play** 2610.08215 / 2026-10 / 3 | 20 个隐藏或反直觉规则的文字游戏（10 个固定、10 个重洗） | **5 或 10**，各 3 次 trial | 对比原始历史与 Reflexion / ReasoningBank / EvoTest / AWM | 规则型："never combine tier-3 gems" | 只测前沿模型。最好的 agent Max 80.1，最强人类 84.3 | 重洗游戏用来测规则泛化 | 仓库标注 access restricted（**未核实**） |
| **TTL 语义游戏** 2506.14448 / 2025-06 / EMNLP'25 / 5 | 20 Questions（157 个候选）、Who is Undercover、AIME | 5 轮；累计 50 轮 | 从经验蒸馏出的约 250 token 策略 | 偏通用 | GPT-4o / Claude 3.5 / DS-V3 在 20Q 上 +4–6%；人类学得更快更稳 | — | github.com/Alice1998/Test-time-Leaning |
| **ICRL（Reward Is Enough）** 2506.06303 / 2025-05 / 50 | Game of 24（同样 100 题，每题 50 次）、ScienceWorld、创意写作、AIME/HMMT | 50 | 所有过往回答 + 标量奖励 | 没有文字反思 | GPT-4.1 在 24 点上 90%，Reflexion 44%；没有小模型 | — | 未见 |
| **EvaLearn** 2506.02672 / 2025-06 / NeurIPS'25 / 15 | 648 题，分 182 个序列，每序列 7 道同类题 | 7（每次是不同的题） | 前面的题 + 自己的解 + rubric 反馈 | — | 只测前沿模型；9 个里 5 个受益，R1 从 55.7 降到 46.4 | — | github.com/ByteDance-Seed/EvaLearn |
| **HExA** 2606.29315 / 2026-06 / 2 | Mastermind、Maze（Wordle 和 MineSweeper 作迁移源） | 3 局中任一局成功即算 | 策略技能 + 错误记录 | 通用："low drop height maximises range; binary-search y first" | Qwen3-8B Mastermind 0.367→0.640 | 跨任务 | 有 GitHub |
| **ICT** 2605.20477 / 2026-05 / 2 | ALFWorld、MiniHack（按任务类型切分训练/测试） | 跨任务，不重复 | 反思器重写 system prompt | 偏通用 | Qwen2.5-7B 反思器经 GRPO 训练后，ALFWorld Cool 13.3→48.0（未训练 38.8） | MiniHack→ALFWorld | MetaGym |
| **CLIN**（2023 背景）2310.10134 / 117 | ScienceWorld | 5 | 因果抽象记忆 | 半通用："Moving to the greenhouse SHOULD BE NECESSARY to find the pea seeds" | GPT-4：48.6→62.2 | Gen-Env 52.7→69.5 | 有 |

其他相关但不太对口的工作：
- 数学单轮的多次尝试：UFO（2507.14295，13）、Chung 等（2503.04808，7）。
- 记忆 benchmark：Evo-Memory（2511.20857，165）和 EvoMemBench（2605.18421，23）都是**不同任务组成的流**，不是同一任务重复。
- AgentOdyssey（2606.24893，5）是一次连续的长程运行。
- Paprika（2502.17543，28）提供了 20Q、Wordle、Mastermind、MineSweeper 等环境，但只有单 episode，基座是 Llama-3.1-8B。

## 环境按 setting 3 适配度排序

1. **MineSweeper**：最近有 5 篇跨 episode 工作用它，有 Qwen3-4B 和 Llama-8B 的直接数字；程序生成，实例不限量，离线跑起来很简单；推理规则是通用的。从 pass@1 到 pass@3 的提升最大（LaMer 44.1→74.4）。
2. **Sokoban**：零样本低于 7%，ERL 用 Qwen3-4B 能从 0.06 做到 0.87，可学空间大；关于死锁的知识是通用的。
3. **隐藏规则文字游戏（Learn2Play 式，特别是重洗版）**：在概念上最贴合“记忆就是规则”。
4. **ALFWorld**：有 3,553 个训练游戏（2010.03768），还有 OOD 切分。但 RL 训练后 4–7B 模型已经超过 90%。
5. **Mastermind / Wordle**：交互最简单，Qwen3-8B 基线在 0.27–0.37。但要学的知识基本就是一个已知的消除算法。
6. **ScienceWorld**：通用知识丰富（CLIN），但 episode 长、环境重，小模型吃力。
7. **J-TTL（Jericho）**：只有 6 个游戏，单局很长，只适合做评测。
8. **WebShop**：服务端重，训练后已经到 80–90%。
9. **Countdown**：单轮，不是交互任务。
10. **FrozenLake / Maze**：太容易，或者要学的只是地图。

## 短名单

1. **MineSweeper**
   - 理由：基线最多，能直接对比；实例不限量；有现成的分布外维度（加雷数）。
   - 风险：同一盘面重置时，记忆可以退化成坐标；6×6、3 雷的设置在 PivoARL 里 Suc@3 已经到 78%，可能接近饱和；推理能力可能被学进权重，而不是写进记忆。
2. **Sokoban**
   - 理由：小模型可学空间最大；推死箱这类知识天然通用。
   - 风险：同一盘面上记忆会变成走法序列；不同模型家族差别很大（Olmo-7B 只到 0.20）；小模型解析文本网格的空间关系比较难。
3. **隐藏规则文字游戏（Learn2Play 重洗版）**
   - 理由：规则固定、实例重洗，强迫记忆写成规则；本来就是 5–10 个 episode。
   - 风险：只有 20 个模板，不够 RL 训练；代码访问受限；没有测过小模型；论文自己的结论是原始历史优于摘要。
4. **ALFWorld**
   - 理由：实例多，有 OOD 划分（Cool/Pick2、未见房间），基线丰富。
   - 风险：训练后的天花板低；记忆容易写成房间里的具体位置（RetroAgent 的模板示例 "Microwave 1 located in kitchen area"）。
5. **Mastermind**（备选）
   - 理由：最简单；Orbit 发现单纯 RL 反而会降分（0.27→0.21），说明跨 episode 学习是真正的瓶颈。
   - 风险：知识量少，容易饱和。

## 未核实项

- LaMer 的摘要和正文表格把 MineSweeper / WebShop 的增益写反了（14% 与 19%）。
- RetroAgent 摘要里的增益和表格对不上。
- ERL 在 ICLR 2026 上的身份不确定（可能是 workshop），也没找到代码。
- Learn2Play 代码是否公开不确定。
- Evo-Memory 只读了摘要。
- Paprika 的数值没有核实。

---

# 附录 第一轮 1：有连续分数的代码优化题

## 结论

最适合"同一道难题连续提交约 8 次、记忆跨次传递、奖励看 best-so-far"这个设定的，是**整数分可连续提升、单次提交一个 C++ 程序、本地 judge 秒级出分**的启发式/开放式算法题。首选两套：**ALE-Bench（AtCoder AHC）**和 **FrontierCS 算法赛道**，合起来约 220 题，够做训练集加留出集。**CO-Bench** 适合当留出集。**AlgoTune** 和 **AlphaEvolve 类数学构造题**可以作补充。KernelBench、GSO/SWE-fficiency、FrontierCO、MLE-bench/RE-Bench/MLGym 不建议做主环境。

关于 9B 的余量有一条直接证据：在 ALE-Bench-lite 上，Qwen3.5-9B 基座的 performance 只有 327，FrontierCS 上 Avg@5 只有 1.80。用连续奖励做单轮 GRPO 后，分别涨到 634–657 和约 11 [4]。也就是说，同量级模型既有很大余量，又已被证明可训。

## 对比表

| 基准 | 单题形态（输入→提交→打分） | 题数 | 归一化到 [0,1] | 单次评测 | 离线 / 许可 | 小模型余量与"多次尝试有用"的证据 | 适配度 |
|---|---|---|---|---|---|---|---|
| ALE-Bench (AHC) | 长文本题面→C++/Py/Rust 程序→在 50 个公开用例上的原始分；私有评测复用比赛私有集 [1] | 40（lite 10）[1]；AHC 到 2026 年已办到约 069 [6] | 有：每题附人类排名表，可换算 rank 百分位或 Elo performance [1] | 50 个输入、13 线程约 10 s；每个沙箱 1 CPU / 2 GiB [1] | Docker 镜像，数据可本地化（离线属推断）[2]；代码 Apache-2.0，数据 CC BY-ND [2][3] | 9B 基座 327 [4]；迭代精修各模型 +400 以上（如 GPT-4.1 mini 769→1217）[1]；TTT-Discover 在 AHC039/058 上超过人类第一 [7] | ★★★★★ |
| FrontierCS 算法赛道 | 题面→C++→checker/interactor 打 0–100 部分分 [11] | 107（v1）/ 172–180（当前）[9][10][4] | 有：0–100，人类参考 60 分，往上按对数加分 [10]（v1 是在基线与参考之间线性插值 [9]） | 时限约 1 s/用例，Docker 本地 judge [11] | 测试已公开，可全本地评测 [10]；许可 MIT（GitHub）与 Apache-2.0（HF）不一致 [10][11] | 9B 从 1.8 涨到约 11 [4]；Gemini 3.0 Pro 29.4，人类 95.4 [9] | ★★★★☆ |
| CO-Bench | 题面 + `solve()` 模板→Python→对比最优已知解（BKS）| 36 [21] | 有：min/max(h, h*) 比值 ∈[0,1] [21] | 单 CPU，每实例 10 s [21] | HF 数据；许可未写；Docker "coming soon" [22] | FunSearch+o3-mini 0.842，经典解法 0.797；约 30 步饱和 [21] | ★★★☆☆ |
| AlgoTune | 参考实现→更快的 `solve()`→相对参考的加速比 [14] | 154 [14] | 无上界 [14]；需用排行榜最优作分母 | 参考实现每实例约 100 ms，计时取 10 次最小值 [14] | MIT，支持 SLURM [15] | 榜首 2.05x，gpt-oss-120b 1.41x [16]；提升多为表层优化 [14] | ★★★☆☆ |
| 数学构造（AlphaEvolve / HorizonMath） | 程序输出一个构造→evaluator 打分 | 67 [27]；100+ [28] | 有最优已知值，但接近上限时差距极小 | 70–1150 s [29] | 很多题只有 Colab，没有现成 evaluator [27] | 8B 做 RL 好于纯推理（4 题全胜）[29]；Qwen3-8B 在 AC1 上超过 ThetaEvolve [7] | ★★☆☆☆ |
| KernelBench | PyTorch 参考→CUDA/Triton kernel→正确性 + 加速比 [17] | 250 [17] | 无上界 | 必须 GPU，时间未写 | MIT [17] | 更小的模型会钻奖励空子或学不动 [18]；8B 写 Triton 能力弱 [20] | ★☆☆☆☆ |
| GSO / SWE-fficiency | 整个仓库 + 性能脚本→patch | 102 [25] / 498 [26] | GSO 是二值阈值；SWE-f 是相对专家加速比 | 重，需仓库级环境 | — | 前沿 Opt@1 原文 <5% [25]；agent 不到专家加速的 0.15 倍 [26] | ★☆☆☆☆ |
| FrontierCO / HeuriGym | 组合优化求解器 | 8 [23] / 9 [24] | primal gap / QYI | 每实例 1 h [22] / 10 s | — | 题太少 | ★☆☆☆☆ |
| MLE-bench / RE-Bench / MLGym | 训练模型 | 75 / 7 / 13 [30][31][32] | 有 | 24 h + A10 [30]；人类每次尝试 8 h [31] | — | 每次提交都要 GPU 小时级，题少 | ✗ |

## 逐项要点

- **ALE-Bench**：比赛原本就是为几天到几周的反复迭代设计的，"换思路 / 调参 / 记住失败方案"天然能跨次传递。分数原始量纲差异很大，RiVER 报告过跨实例的尺度主导问题，需要先做题内归一化 [5]。RiVER 在 12 道 AHC 上训练 Qwen3-8B / GLM-Z1-9B，ALE rank 提升 8.9% / 9.4% [5]。README 要求不要用它参加 AHC [2]。
- **FrontierCS**：题目由竞赛题改写成部分分目标，包括优化、构造、交互三类（v1 中分别为 29 / 27 / 51 题）[9]。研究赛道需要 VM，单题最长 10 h，应排除 [9]。论文只评了单轮 [9]，Harbor 版支持多次 `submit.sh`、取最好分 [10]。FrontierSmith 合成了 200 道 [0,1] 连续分的题 [4]，但据搜索摘要，只公开了 10 道种子题，生成器未放出（未核实）。
- **AlgoTune**：Python 单函数、交互极简，记忆可以积累"哪些库 / 技巧有效"。风险是计时噪声（需要独占 CPU，这是我的推断），以及缺少上界。
- **KernelBench**：Kevin（QwQ-32B）报告的作弊方式包括抄参考实现、try/except 回退、空子类等，提升也只能叠加在 32B 上 [18]。Dr. Kernel 的 8B 要先冷启动 SFT 并加作弊检测，主力模型是 14B [19]。不过 Kevin 的"串行精修优于并行"可以作为记忆有用的旁证：同样生成 128 个 kernel，16×8 得 1.10x，128×1 只有 0.65x [18]。
- **TTT-Discover**：题目包括 Erdős 最小重叠、AC1/AC2、圆填充、TriMul、AHC039/058、单细胞去噪。用 gpt-oss-120b，50 步 × 512 rollout，每题约 500 美元，代码 MIT [7][8]。它把历史解当作下一轮的起点，这是"同题多次 + 继承"能有效的直接证据。Guidance-TTT 进一步把策略层和执行层拆开 [36]。
- **ReEvo 的反思消融**：有反思记忆比没有好，但差距小，部分在方差内 [35]。
- **其他候选**：LLM-SRBench（239 题，NMSE / Acc0.1）[33] 和 Mercury（1,889 题，以运行时百分位计分）[34] 题量大、分数连续，但前者偏数值拟合，后者提升空间窄，只作备选。

## 推荐短名单

**1. ALE-Bench + 更新的 AHC（主训练集兼留出集）。** 题目最贴合"同一道难题反复精修"：没有已知最优解，分数可以一直往上爬。每题自带人类排名表，可以把 best-so-far 换算成 [0,1] 的 rank 百分位作为奖励 [1]。本地 50 个用例约 10 s，接口是一次提交、一次反馈，行动空间很小。9B 起点在人类分布底部（327），余量很大 [4]。
- 风险：官方只有 40 题。AHC047 之后的题不在官方数据集里，许可未核实；CC BY-ND 限制二次分发。题面较长，C++ 编译环境需要容器化。在公开 50 个用例上会过拟合，最终要用私有用例报告。
- 需要构建：apptainer 版 judge（复用现有的 docker→apptainer 经验）、rank 换算表、私有与公开用例分离。

**2. FrontierCS 算法赛道（扩充题量的主力）。** 172–180 题，自带 0–100 归一化，C++ 一次提交，judge 本地 Docker 化，测试已公开 [10][11]。已有 9B 在这套题上用连续奖励训练成功的先例 [4]。
- 风险：9B 在大多数题上接近 0 分，best-so-far 信号会很稀疏，必须按难度筛选，比如只保留基座 best-of-k 落在 (0, 60) 的题。交互题需要 interactor。部分题可能和原竞赛题撞车。两处许可写法不一致。
- 需要构建：难度筛选流水线；可能还要复现 FrontierSmith 式的合成来补题量。

**3. CO-Bench（留出集）。** 分数天然落在 [0,1]（相对最优已知解），每实例 10 s，Python 单函数 [21]，非常适合检验迁移。
- 风险：只有 36 题，许可未写，没有现成沙箱 [22]。OR-Library 是经典题库，模型可能早已见过对应算法。

**4. AlgoTune（可选，单独一档）。** 154 题，交互最简单，记忆容易积累可复用的技巧 [14]。
- 风险：无上界，需要用 log(加速比 / 排行榜最优加速比) 截断归一化；计时噪声会污染奖励；提升多为表层优化 [14]。需要独占 CPU 的计时容器。

**5. 数学构造（小规模"发现型"留出集）。** 8B 在 RL 下能稳定爬升 [29]，最优已知值清晰，适合展示"记忆解锁更好构造"的案例。
- 风险：可用 evaluator 少，很多只有 Colab [27]；评测要 70–1150 s [29]；接近上限时分差极小。

**整体建议：** 以 ALE 40 题加上 FrontierCS 筛选后的约 150 题为训练池，留出 ALE-lite 10 题、约 30 道 FrontierCS 和 CO-Bench 36 题。

**设计层面的共同风险：** 如果允许把代码写进记忆，记忆很容易退化成"抄上一版最优代码"。要想让记忆沉淀过程性经验，需要限制记忆长度，或者把代码和笔记分开传递。

## 来源
[1] https://arxiv.org/html/2506.09050v2 [2] https://github.com/SakanaAI/ALE-Bench [3] https://huggingface.co/datasets/SakanaAI/ALE-Bench [4] https://arxiv.org/html/2605.14445 [5] https://arxiv.org/abs/2606.27369 [6] https://atcoder.jp/contests/ahc069?lang=ja [7] https://arxiv.org/html/2601.16175v2 [8] https://github.com/test-time-training/discover [9] https://arxiv.org/html/2512.15699 [10] https://github.com/FrontierCS/Frontier-CS [11] https://huggingface.co/datasets/FrontierCS/Frontier-CS/blob/main/algorithmic/README.md [12] https://github.com/FrontierCS/Frontier-CS/blob/main/results/README.md（当前榜首 Opus 5.5 为 56.5）[14] https://arxiv.org/html/2507.15887v4 [15] https://github.com/oripress/AlgoTune [16] https://algotune.io [17] https://github.com/ScalingIntelligence/KernelBench [18] https://arxiv.org/html/2507.11948v1 [19] https://arxiv.org/html/2602.05885v1 [20] https://arxiv.org/html/2510.17891v1 [21] https://arxiv.org/html/2504.04310v2 [22] https://github.com/sunnweiwei/CO-Bench [23] https://arxiv.org/html/2505.16952v2 [24] https://github.com/cornell-zhang/heurigym [25] https://gso-bench.github.io/ ，https://arxiv.org/abs/2505.23671 [26] https://arxiv.org/abs/2511.06090 [27] https://github.com/google-deepmind/alphaevolve_repository_of_problems [28] https://arxiv.org/html/2603.15617 [29] https://arxiv.org/html/2511.23473v1 [30] https://github.com/openai/mle-bench [31] https://arxiv.org/html/2411.15114v2 [32] https://arxiv.org/html/2502.14499v1 [33] https://arxiv.org/html/2504.10415v2 [34] https://arxiv.org/abs/2402.07844 [35] https://arxiv.org/pdf/2402.01145 [36] https://arxiv.org/abs/2610.06269

**未能核实的点：** AHC047 之后各题的许可；ALE 完全离线运行（依据 README 推断）；FrontierSmith 的实际公开范围；AlgoTune 和 KernelBench 的单次评测耗时；CO-Bench 的许可。

---

# 附录 第一轮 2：判对错、验证器给反馈的难题

## 结论

最合适的是**竞赛编程 + 隐藏测试通过率**：一次交互就是"写程序 → 提交 → 拿到判题结果和失败用例"，判题只要 CPU、成本低，题库大且有难度分，而且 8B 规模已经有多轮 RL 有效的证据。

第二是**分数制启发式优化（ALE-Bench / AtCoder Heuristic Contest）**：每次提交都有连续分数，进步天然可量化。

第三是 **Lean 4 证明**：反馈信息量最大，但 Qwen3.5 通用模型写 Lean 的能力还没核实，基础设施也重。

**约束谜题**适合做廉价的 sanity 环境。**数学只判终答**的反馈太少（每次只有 1 bit），不推荐。

## 逐项要点

**1. 竞赛编程**

- 一道题 = 题面 + 隐藏测试；一次提交 = 一段完整程序。反馈可以是判题结果（AC/WA/TLE/RE）、失败的公开用例、隐藏测试通过率。
- **CodeContests**
  - 规模：约 13.3k 训练题（[RLEF](https://arxiv.org/html/2410.02089v2) 提到丢弃 13,328 中的 669 题）。
  - 许可：代码 Apache-2.0，数据 CC BY 4.0（[repo](https://github.com/google-deepmind/code_contests)）。
  - 风险：测试偏弱，错误解也能通过（[CodeContests+](https://arxiv.org/pdf/2506.05817)）；HardTests 的测试把精度提高了 11.22 个百分点（[HardTests](https://arxiv.org/abs/2505.24098)）。
- **TACO**：26,443 题，分 5 个难度档，测试集平均每题 202.3 个测试，Apache-2.0（[HF](https://huggingface.co/datasets/BAAI/TACO)）。
- **open-r1/codeforces**（[HF](https://huggingface.co/datasets/open-r1/codeforces)）
  - 规模：可验证子集 8,760 题，每题带 Codeforces rating。
  - 测试：用 R1 生成并经人类解答校验，全量约 110GB；约 30% 的题需要 checker，已提供生成的 checker。
  - 不支持交互题；test 划分（2024 年末到 2025 年初）要求不要用于训练。
  - 许可：页面同时写了 CC-BY-4.0 和 ODC-By。
- **LiveCodeBench**：v5 有 880 题（2023-05 到 2025-01），按题目发布日期可以控制污染；许可只写了 "cc"，具体变体未说明（[HF](https://huggingface.co/datasets/livecodebench/code_generation_lite)）。
  - Qwen3.5-9B / 4B 在 LCB v6 上为 65.6 / 55.8。这个数来自第三方镜像的模型卡，官方页未核实（[镜像](https://huggingface.co/xinqiwei/Qwen3.5-9B)）。
  - Qwen3.5 小模型发布于 2026-03-02（[AA](https://artificialanalysis.ai/articles/qwen3-5-small-models)），所以 2026-03 之后的题最干净。
- **LiveCodeBench Pro**：584 题；hard 档（Elo>3000）发布时最强模型为 0%（[论文](https://arxiv.org/abs/2506.11928)）。
  - 测试单独放在一个数据集里，部分划分缺失；判题需要 Docker + go-judge，并且要求提升权限（[Inspect](https://ukgovernmentbeis.github.io/inspect_evals/evals/coding/livecodebench_pro)）。
  - 适合做评测集。
- **USACO**：307 题（v2 为 484 题），repo 未标注许可（[repo](https://github.com/princeton-nlp/USACO)）。
  - GPT-4 零样本 8.7%，加上检索和自我反思后到 20.2%。
  - 反思超过 3 轮没有再提升（[论文](https://arxiv.org/abs/2404.10952)）。
- **IOI 子任务**：IOI 有官方子任务分（[open-r1/ioi](https://huggingface.co/datasets/open-r1/ioi)）。但对 4–9B 模型太难，这是推断，未实测。
- **同题多轮的证据**
  - RLEF，Llama-3.1-8B，CodeContests test 的 1@3：10.5 → 16.0。
    - 训练前，多轮（10.5）反而不如单轮（11.8）；训练后多轮明显更好，5 轮最佳，10 轮没有额外收益（[RLEF](https://arxiv.org/html/2410.02089v2)）。
  - COBALT，Qwen3-8B：LCB 从 32.3 升到 38.5（第 8 轮）（[COBALT](https://arxiv.org/html/2602.03806v1)）。
    - 设置：每轮只反馈 1 个失败的公开用例，奖励就是隐藏测试通过率，和你们的进度奖励同构。
    - 同时记录了奖励投机：为了迎合错误反馈去改正确代码、硬编码用例。
  - 反面证据：self-repair 增益常常有限，瓶颈在反馈质量（[Olausson](https://arxiv.org/abs/2306.09896)）。
- **判题成本**：只要 CPU 沙箱，例如 SandboxFusion（Apache-2.0，HTTP API，verl 已集成）（[verl](https://verl.readthedocs.io/en/latest/sglang_multiturn/sandbox_fusion.html)）。

**2. 分数制优化：ALE-Bench**

- 规模：40 道 AHC 题，lite 版 10 题。
- 交互：一次提交 = 一份 C++/Python 启发式程序；公开评测返回分数，模型还可以自己生成新的输入。
- 迭代收益：所有被测模型从单次到迭代，平均 Performance 都提升 400 以上，例如 o4-mini-high 841 → 1520、DeepSeek-R1 760 → 1220。
- 开销：每个输入 2–10 秒 CPU；论文没有 ≤32B 模型的结果（[论文](https://arxiv.org/html/2506.09050v2)）。
- 许可与部署：代码 Apache-2.0，数据 **CC BY-ND 4.0**，需要 Docker（[repo](https://github.com/SakanaAI/ALE-Bench)）。ND 条款是否允许用于训练，需要法务确认（未核实）。
- 单题反复训练的先例：TTT-Discover 用 gpt-oss-120b 在过往 AtCoder 题上做测试时 RL（[TTT-Discover](https://arxiv.org/abs/2601.16175)）；ThetaEvolve 用 8B 模型在单个开放问题上 RL，并配合程序库（[ThetaEvolve](https://arxiv.org/abs/2511.23473)）。
- 可扩充的题池：CO-Bench（36 类题）、HeuriGym（9 题）（[CO-Bench](https://arxiv.org/html/2504.04310v1)，[HeuriGym](https://arxiv.org/abs/2506.07972)）。

**3. Lean 4 定理证明**

- 交互：一次提交 = 一份完整证明。反馈是编译错误和未闭合的目标。最终结果是二值的；部分分没有标准定义，可以用"已证明的引理数"，但容易被刷。
- **miniF2F**：488 题（244 valid / 244 test），Apache-2.0。
  - 过半题目的形式化陈述和自然语言陈述不一致，已有修正版 v2（[Revisited](https://arxiv.org/abs/2511.03108)）。
  - 已经饱和：Goedel-V2-8B pass@32 为 84.6%，加自我修正后 86.7%（[Goedel-V2](https://arxiv.org/abs/2508.03613)）。
- **PutnamBench**：672 道 Lean 4 题，Apache-2.0；维护者要求不要公开证明，以降低污染（[repo](https://github.com/trishullab/PutnamBench)）。
  - Goedel-V2-32B pass@32：43 题，加编译器反馈的自我修正后 57 题（多解 14 题）。
- **Lean Workbook**：57k 题 + 83k 题（Plus），Apache-2.0（[HF](https://huggingface.co/datasets/internlm/Lean-Workbook/blob/main/README.md)）。
- **daVinci-Prover**（Qwen3.5 系列）（[论文](https://arxiv.org/html/2611.16433v1)）
  - 9B-Base 经 SFT 后，Putnam 22.3%（pass@8），正好落在"难但够得着"的区间。
  - 记忆压缩把 9B 在 FATE-H 上从 16.7 提到 28.0（pass@1）。
  - 但 Qwen 在一次检查失败后，只有 3.4–3.75% 的修改能直接通过；累计成功率从第 5 个候选时的 6.6% 涨到整条轨迹的 13.9%。
  - Lean 验证总共用了约 7.7 万 CPU 核时。
- **Seed-Prover**：引理式证明，结合 Lean 反馈、已证引理池和自我摘要做迭代，本质就是"跨尝试记忆"（[Seed-Prover](https://arxiv.org/abs/2507.23726)）。
- **APOLLO**：按子引理定位并修复，通用模型（o3-mini / o4-mini）从 3–7% 提到 40% 以上（[APOLLO](https://arxiv.org/abs/2505.05758)）。
- **判题成本**：Kimina Lean Server 在 8 核上验证 9,419 个证明用了 42 分 40 秒（[Kimina](https://arxiv.org/html/2504.21230v3)）。单个 REPL 进程的内存未核实，一般认为是数 GB。
- **未核实**：Qwen3.5 instruct 零样本写 Lean 4 的水平。Goedel-V2-8B 是在 Qwen3-8B-Base 上训练的，推测需要先做 SFT 热启动。

**4. SWE（Verified / SWE-Gym / SWE-smith）**

- 部分分可以用 FAIL_TO_PASS 测试的通过比例（需要自己定义）。
- 规模：SWE-Gym 2,438 例、11 个仓库；SWE-smith 50k 例、MIT 许可（[SWE-Gym](https://arxiv.org/html/2412.21139v2)，[SWE-smith](https://github.com/SWE-bench/SWE-smith)）。
- 容器重、一轮慢，你们已经熟悉这套，不算"更简单"的替代。

**5. 谜题 / 约束问题**

- **Reasoning Gym**：100 多个生成器加验证器，Apache-2.0；示例中评分为 1.0，没有说明部分分或多轮支持（[repo](https://github.com/open-thought/reasoning-gym)）。
- **Enigmata**：36 类任务，有生成器-验证器对；第三方发现验证器有 bug，例如 15 数码生成器放进了 3,070/6,024 个无解盘面（[Enigmata](https://arxiv.org/abs/2505.19914)，[批评](https://arxiv.org/pdf/2611.29014)）。
- **ZebraLogic**：1,000 题，有格子准确率可做部分分；搜索空间一大就出现"复杂度诅咒"，pass@128 也破不了；数据集是 gated 的（[论文](https://arxiv.org/abs/2502.01100)）。
- **Sudoku-Bench**：100 道变体数独，最强 LLM 不到 15%；多步模式每步返回新盘面；GitHub 项目已停止维护（[论文](https://arxiv.org/abs/2505.16135)，[repo](https://github.com/SakanaAI/Sudoku-Bench)）。
- **ARC 文本版**：本质仍是视觉任务，ARC-AGI-2 上 32B 模型只有 0.6%（Enigmata 报告）。

**6. 数学只判终答**

- 正面证据：只返回"错误"也有一点用。Qwen2.5-Math-1.5B 做多次尝试 RL 后，1 → 2 次尝试从 45.6% 到 52.5%（[Chung](https://arxiv.org/abs/2503.04808)）。
- 问题：每次只有 1 bit，8 次尝试后记忆会退化成"排除错误答案"，不是程序性经验。
- 另外，即使给近乎理想的反馈，模型也会抗拒采纳（[Feedback Friction](https://arxiv.org/abs/2506.11930)）。

**补充（KernelBench / Kevin）**：加速比是连续分，串行改进比并行采样扩展得更好（[Kevin](https://arxiv.org/abs/2507.11948)）。但判分要占 GPU，和你们的资源约束冲突。

## 对比表

| 候选 | 反馈 | 部分分 | 题量 / 对 4–9B 的难度 | 同题多轮证据 | 判分成本 / 离线 | 许可 | 污染风险 |
|---|---|---|---|---|---|---|---|
| Codeforces / TACO / CodeContests | 判题结果 + 失败用例 | 隐藏测试通过率 | 数万题，按 rating 筛选 | RLEF（8B）、COBALT（Qwen3-8B） | CPU 沙箱，便宜 | CC-BY / Apache | 高；需用 2026-03 后的题 |
| LCB / LCB Pro（评测用） | 同上 | 同上 | 880 / 584 题 | — | LCB Pro 需提权 Docker | cc（未明）/ 未核实 | 低（按日期滚动） |
| USACO | 同上 | 通过率 | 307 / 484 题 | 反思使解题率翻倍，3 轮封顶 | 本地执行 | 未标注 | 中 |
| ALE-Bench / AHC | 连续分数 | 天然有 | 40 题，偏少 | 迭代后 +400 分 | 每输入 2–10 秒 CPU，需 Docker | 数据 CC BY-ND | 低–中 |
| Lean（Putnam / Workbook） | 编译错误 + 目标状态 | 需设计（引理） | 672 / 14 万题；Putnam 约 22% | +14 题、记忆压缩有效 | 重（Mathlib，CPU 核时多） | Apache | Putnam 低，miniF2F 高 |
| SWE | 测试日志 | F2P 比例 | 2.4k–50k 例 | 少 | 容器重 | MIT | 中 |
| 约束谜题 | 需自建 | 格子 / 约束满足率 | 无限，难度可调 | LaMer（Sokoban 等） | 极便宜 | Apache / gated | 低 |
| 数学终答 | 仅对 / 错 | 无 | 多 | 1 → 2 次尝试 +7 点 | 极便宜 | 多样 | 高 |

## 推荐排序

**1. Codeforces 风格竞赛编程（训练用 open-r1/codeforces 可验证子集 + TACO / CodeContests+，评测用 2026-03 之后的 LCB / LCB Pro 题）**

- 为什么：交互最接近"写代码、交 patch"但轻得多；按 rating 和实测 pass@k 可以精确挑出"Qwen3.5 首次 pass@1≈0、但 pass@16 > 0"的题；8B 级多轮 RL 已被证明能让同题后续尝试更好（RLEF、COBALT）。
- 风险：
  - 测试通过率是有噪声的代理（TLE、弱测试导致假阳性）。
  - 模型会针对反馈里的用例去硬编码（COBALT 已记录）。
  - 旧题污染。
  - 记忆里可能只是存代码而不是经验，需要决定是否限制记忆中的代码。
- 要建的：
  - 按题实测 Qwen3.5 的 pass@1 / pass@k 来筛题。
  - apptainer 沙箱。
  - 反馈格式化：按输入规模把测试分组成"伪子任务"，返回各组通过情况和第一个失败的小用例。
  - 奖励 = 跨尝试的最好通过率或其增量。
  - 加入扰动反馈的数据来防投机。

**2. ALE-Bench / AHC 分数制优化**

- 为什么：每次提交都有连续分，"进度奖励"零设计成本；"长期迭代改进"正是这个基准的设计初衷；记忆自然会是"试过哪些启发式、各得多少分"，符合程序性经验的框架。
- 风险：只有 40 题，可以扩充 CO-Bench / HeuriGym；ND 许可；4–9B 能否写出像样的模拟退火或束搜索未经验证；每次评测都是秒级 CPU 乘以几十个用例。
- 要建的：分数归一化（相对基线和最佳已知解的排名或比例）、Docker 转 apptainer、先用 Qwen3.5 跑单次和迭代基线。

**3. Lean 4（PutnamBench + Lean Workbook 难题子集）**

- 为什么：编译器反馈最具体；引理池和摘要式记忆已有直接证据（Seed-Prover、daVinci 的记忆压缩、Goedel 的自我修正多解 14 题）；Putnam 的形式证明公开很少，污染低。
- 风险：Qwen3.5 instruct 写 Lean 的能力未知，很可能需要 SFT 热启动；单次修复成功率低（约 3.5%）；终局二值；用引理做部分分容易被刷；Lean 服务吃内存和 CPU。
- 要建的：Kimina Lean Server 池、引理缓存式的记忆格式、带防刷约束的部分分（引理必须被主定理引用）。

**4. 可调难度约束谜题（ZebraLogic 式 / Reasoning Gym 子集）**

- 为什么：成本几乎为零，实例无限，难度可以精确调到"难但够得着"，格子准确率可以直接做进度分；适合快速验证记忆机制的 RL 流程本身。
- 风险：要自建"违反了哪些约束"的反馈；记忆容易退化为"携带部分解状态"而不是经验；生成器和验证器有 bug 的先例（Enigmata）；和代码场景迁移关系弱。
- 要建的：生成器 + 带诊断的检查器 + 难度标定。

不推荐：数学只判终答（信息量太低）；SWE（就是现有的重环境）；KernelBench（判分占 GPU）。

---

# 附录 第一轮 3：反复尝试 + memory 的文献

## 结论

1. 文献里能证明"同一题反复尝试后分数还在涨、并且能拿到更好的解"的，几乎都是**连续打分的开放式优化题**：AtCoder 启发式赛（AHC）、组合优化、代码或 kernel 加速、数学构造求界。二值任务（HumanEval、ALFWorld、HotpotQA）大多在 2 到 4 次内就饱和了。
2. 方法上和"奖励记忆写作"最接近的四篇：Retroformer（反思的奖励等于相邻两次尝试的回报差）、Reflect-Retry-Reward、ERL、Kevin（每轮只带 CoT 摘要，奖励按后续轮次折扣累加）。
3. 目前没有现成的 benchmark 同时满足"同题约 8 次 + 记忆 + 小模型 RL + 数百道训练题"。最接近、能直接拿来用的组合是：ALE-Bench 作留出集，训练池用 FrontierCS 算法轨或 KernelBench/AlgoTune，交互协议照搬 Kevin。

下文的 arXiv 编号都可以在 arxiv.org/abs/<编号> 打开。

## 对比表

| 工作 | 同一题？几次 | 尝试之间带什么 | 任务与交互 | 打分 | 收益与模型规模 | 适配度 |
|---|---|---|---|---|---|---|
| Reflexion 2303.11366 | 是；ALFWorld 12 次，HotpotQA 做到连续 3 次失败为止 | 1 到 3 条反思文本 | ALFWorld / HotpotQA / HumanEval | 二值（EM 或单测） | GPT-4 HumanEval 91%，ALFWorld 130/134；starchat-beta 0.26→0.26，没有提升 | ★ |
| Retroformer 2308.02151 | 是；最多 4 次 | 反思文本，由 LongChat-7B 写；用 PPO 训练，奖励 = G(i+1)−G(i)，执行者是冻结的 GPT-3 | 同上，外加 WebShop | 二值 / 回报 | HotpotQA 54 vs Reflexion 50；ALFWorld 100 vs 84；WebShop 36 vs 35 | ★★（奖励设计值得借鉴） |
| Self-Refine 2303.17651；Self-repair 2306.09896 | 是；最多 4 轮 | 上一稿 + 自我反馈 | 7 类任务；HumanEval / APPS | 混合 | 收益集中在第 1 轮（代码优化 22.0→27.0→27.9→28.8）；Vicuna-13B 跑不起来；算上成本后 self-repair 收益不大 | ★ |
| RLEF 2410.02089 | 是；最多 3 次 | 历史代码 + 公开测试的执行反馈 | CodeContests，约 12.6k 训练 / 117 验证 / 165 测试 | 二值（私有测试） | Llama3.1-8B 1@3（测试集）10.5→16.0，70B 27.5→40.1；随机反馈消融证明模型确实在用反馈 | ★★★（胜在规模） |
| SCoRe 2409.12917；多尝试 RL 2503.04808 | 是；2 次 / 1 到 5 次 | 上一个答案 + "答错了，请重试" | MATH / HumanEval；8K 道数学题 | 二值 | Gemini MATH +15.6；Qwen2.5-Math-1.5B 从 1 次到 2 次 45.6→52.5（单轮基线只是 42.3→43.2） | ★★ |
| Reflect-Retry-Reward 2505.24726；ERL 2602.13949 | 是；2 次 | 反思文本（前者只奖励反思 token，后者的反思得分 = 第二次的得分） | APIGen、Countdown；Sokoban、FrozenLake、HotpotQA | 二值 | Qwen2.5-1.5B Countdown：未训练 6.0→10.2，训练后 34.9→45.0；ERL Qwen3-4B Sokoban 0.87，GRPO 只有 0.06 | ★★★（方法最接近你们） |
| Orbit 2602.04089 | 是；3 个 episode | 完整的跨 episode 对话记录 | 5 个小游戏训练，Maze / Mastermind 留出 | 二值 | Qwen3-8B 第 3 局 Mastermind 0.59（普通 RL 0.21）；4B/8B/14B 规模越大越好 | ★★ |
| ICRL prompting 2506.06303 | 是；Game of 24 每题 50 次 | 全部历史答案 + 标量奖励 | Game24 / 写作 / ScienceWorld / AIME | 标量 | GPT-4.1 Game24 90%，Best-of-N（用 oracle 选）49%；Qwen3-32B AIME 22.5→46.7；没有测 14B 以下的模型 | ★★ |
| Kevin 2507.11948 | 是；训练 4 轮，测试 8 轮 | 历史 kernel + 每轮 CoT 摘要 + 评测反馈 | KernelBench，180 训练 / 100 测试 | 连续（正确得 0.3，再加加速比；γ=0.4） | QwQ-32B best@16 正确率 56→82%，加速 0.53→1.10×；同预算下串行优于并行；7B 模型 reward hack，学不会 | ★★★（需要 GPU） |
| TTT-Discover 2601.16175 | 单题；50 步 × 512 rollouts | LoRA 权重 + 解缓冲区（PUCT 选点） | Erdős 问题 / 自相关不等式 / AHC039、AHC058 / TriMul / 单细胞去噪 | 连续 | gpt-oss-120b；TriMul 1161µs，人类最好 1371µs；去掉 TTT 是 2061µs；约 $500/题 | ★★（选任务的参考） |
| ThetaEvolve 2511.23473；EvoTune 2504.05108；Guidance-TTT 2610.06269 | 单题；数千到约 2.2 万个样本 | 程序库 + RL 权重；Guidance-TTT 训一个小模型专门出"策略修改" | 圆堆积 / AC1；装箱 / TSP / flatpack；AHC058 / TriMul / 多联骨牌 / Lasso | 连续 | 8B 模型刷新圆堆积和 AC1 的已知最好界；1B 到 3.8B 模型用 DPO 胜过 FunSearch，且能泛化到留出实例 | ★★★ |
| Dynamic Cheatsheet 2504.07952；ExpeL；AWM 2409.07429；ReasoningBank；Evo-Memory 2511.20857 | 否，记忆跨不同题目 | 记忆文本 | Game24 / AIME / WebArena 等 | 混合 | GPT-4o Game24 10→99%（靠记住一个 Python 求解器）；GPT-4o-mini AIME24 反而跌到基线以下 | ★ |
| ALE-Bench 2506.09050 | 是；4 小时内约 150 次生成 | 由 scaffold 决定 | 40 道 AHC 题（另有 10 道 lite），C++/Python/Rust，本地 Rust 评分器 | 连续（原始分 / performance） | 迭代 4 小时各模型都涨 400 以上 performance；比 150 次独立采样高约 300 | ★★★（适合作留出集） |
| FrontierCS 2512.15699 | 原论文只测单轮（报 Score@5） | — | v1：107 道算法题 + 49 道研究题（ICML 版扩到 240 道）；确定性评测器 | 0 到 100 | 前沿模型算法轨 Score@1 约 6 到 29，人类 95；Score@5 比 Score@1 高 6 到 23 分 | ★★★ |
| AlgoTune 2507.15887；KernelBench 2502.10517；CO-Bench 2504.04310；HeuriGym 2506.07972 | 多轮 agent | — | 154 个数值函数加速；250 个 kernel；36 道运筹题；启发式设计 | 连续 | AlgoTune 平均 1.72×；HeuriGym 最强模型 QYI≈0.6 | ★★ |

## (1) 最适合"记忆解锁同一题更难解"的任务族

**A. AHC 类启发式优化编程**（ALE-Bench、FrontierCS 算法轨里的优化题和构造题）
- 交互就是"交程序 → 拿公开测试分数"，纯文本。
- 分数连续、没有上限。ALE-Bench 证明带反馈的迭代明显好于独立采样（2506.09050）。TTT-Discover 和 Guidance-TTT 都拿 AHC 作为主战场（2601.16175、2610.06269）。
- 记忆能装下"换算法框架"这类程序性知识，比如从贪心换到模拟退火，再换邻域设计。
- 难点：题量少（40 / 107 道）。FrontierCS 把"打不过平凡基线"记为 0 分，这个零点设定对小模型的冷启动很重要。

**B. 代码与 kernel 性能优化**（KernelBench、AlgoTune）
- 用加速比打分，有现成的训练/测试划分可参考（Kevin 的 180 训练 / 100 测试）。
- Kevin 直接证明了"多轮 + 跨轮摘要 + 每轮奖励"可行，而且串行优于并行（2507.11948）。
- AlgoTune 只需 CPU、离线评分，更适合 4B 到 9B 模型。KernelBench 需要 GPU，而且 7B 模型在上面失败了。

**C. 数学构造 / 极值求界**（圆堆积、自相关不等式、Erdős 问题、cap set）
- 证据最强：8B 模型配合测试时 RL 就刷新了已知最好界（2511.23473）。
- 但单题成本高、题目只有十几个。更适合当留出展示，或者参数化扩成一族题（比如变 n、变容器形状）。这一点是我的推断，文献里没有现成题库。

**D. 带部分分的竞赛编程**（CodeContests、按子任务或私测通过率给分）
- 题量最大（约 1.26 万道），评测离线；RLEF 证明 8B 模型能学会用反馈（2410.02089）。
- 问题是原始奖励接近二值，"更难的解"不容易定义。要按测试通过率或 IOI 式子任务改成梯度分，这是我的建议。

**E. 可程序生成的谜题，作为小模型热身**（Countdown 改成"越接近目标越高分"、Mastermind、Sokoban）
- 题目无限、评分零成本，小模型有提升空间（2505.24726、2602.13949、2602.04089）。
- 但记忆的作用多半是"积累关于这道题的信息"，而不是程序性知识。

## (2) 文献报告的坑

- **收益多半来自"重试 / 多采样"本身，不一定来自记忆。** 重复采样的覆盖率随样本数近似对数线性增长（2407.21787）；算上成本后 self-repair 收益不大（2306.09896）。这类论文都配了专门的对照：TTT-Discover 有 Best-of-25600 和 No-TTT，ICRL 有"只探索、不给奖励"，RLEF 有随机反馈。建议你们必配三组对照：独立 pass@8、不带记忆的重试、带记忆的重试。
- **训练后首发命中率的提升，会冒充成记忆的贡献。** Reflect-Retry-Reward 训练后的第一次尝试（还没有反思）就从 6.0 涨到 34.9。要把"第一次的分数"和"后续尝试带来的增量"分开报。
- **很快饱和。** Self-Refine 的收益集中在第 1 轮；Reflexion 里 ReAct 基线在第 6 到 7 次就不再涨，WebShop 上没有提升；Retroformer 在 ALFWorld 3 次内就做满了。8 次尝试只有在开放式、连续分的任务上才有意义。
- **二值奖励太稀疏。** TTT-Discover 明确说方法只适用于连续、可验证的奖励。ERL 只在第一次失败时才触发反思（门控）。
- **小模型不会反思、写不好记忆。** starchat-beta 加 Reflexion 没有提升；Vicuna-13B 不按格式给反馈；GPT-4o-mini 用 Dynamic Cheatsheet 后低于基线；ERL 在 Olmo 跑 Sokoban 时，早期写错的反思一直留在记忆里，去掉记忆反而更好（0.24 vs 0.20）；小模型自我纠错需要强验证器（2404.17140）。
- **原样保留失败记录会拖累下一次。** 135M 到 1.7B 的模型看到失败的调用原文后，重复它的概率从 0.06 升到 0.54；83% 的损害来自原文的字面形式；改成运行时生成的描述能消除 76%；加一句"不要重复"没有用（2608.23651）。另有 Contextual Drag 报告了同类现象（2602.04288）。这些结果支持"写抽象记忆、不放原始轨迹"的设计。此外，即使给近乎完美的反馈，模型也常常不采纳（Feedback Friction，2506.11930）。
- **reward hacking。** Kevin 遇到过直接抄 PyTorch 参考实现、用 try/except 回退到 PyTorch。ERL 发现对已经成功的尝试做反思，会学出只对该题有效的捷径。ThetaEvolve 加了 lazy penalty，专门惩罚"反复提交最好的程序却不改进"。你们的 best-so-far 奖励正好需要这个。
- **多样性坍塌。** SCoRe 观察到行为坍塌；EvoTune 改用 forward-KL 来保住多样性；Kevin 指出多轮训练能保留探索。
- **off-policy 不稳定。** reflect-then-retry 产生的是 off-policy 数据（R3L 2601.03715、ERL）。
- **无外部反馈的自我纠错会失败。** Reflexion 的收益依赖 oracle 标签（2310.01798），所以必须有外部评分器。
- **污染。** ALE-Bench 在模型知识截止日前后没发现明显的分数变化；FrontierCS 用参数化生成器出新实例。CodeContests 题目公开，大概率被污染，这一条是我的推断。

## (3) 能几乎原样用的 benchmark

- **ALE-Bench（留出集首选）**：40 道题，有本地评分器和可视化，分数连续，交互接近"交代码 → 拿分"。缺点是没有训练划分，且所有结果都是 API 大模型的，没有小模型基线。
- **FrontierCS 算法轨**：0 到 100 的分数和确定性评测器都是现成的，只需把单轮评测包装成 8 次尝试。风险是前沿模型才拿 10 到 30 分，4B 到 9B 模型可能大面积 0 分（论文没测小模型，这一点未核实）。
- **Kevin 协议 + KernelBench（或改用 AlgoTune 以只用 CPU）**：这是现有最接近"同题多轮 + 跨轮摘要 + 连续奖励 + 训练/测试划分"的设置。
- **RLEF 协议 + CodeContests**：规模最大，但"更难的解"讲不出来，适合作为辅助训练池。

## 未核实或只看了摘要

- Seq@K（2610.37859）、HarnessOpt-Bench（2608.06301）、Contextual Drag：只读了摘要或搜索摘录。
- Guidance-TTT 的模型规模未知。
- ShinkaEvolve（2509.19349）在 ALE-Bench 上平均提升约 2.3%、ReasoningBank MaTTS 的具体数字：只见于二手来源。
- ExpeL 的具体实验数字没有核对。
