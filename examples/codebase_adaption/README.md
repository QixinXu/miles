# Codebase Adaptation: memory co-training on Miles

This directory trains a model to solve a sequence of repository issues while
writing and reading its own memory. It contains only training glue. The
benchmark (task, issue containers, grading) lives in Continual Learning Bench
(`CLBENCH_ROOT`, default `/home/qixinx/continual-learning-bench`), which the
rollout imports at runtime.

- [1. What one training sample looks like](#1-what-one-training-sample-looks-like)
- [2. Experiments: one script each](#2-experiments-one-script-each)
- [3. How to launch](#3-how-to-launch)
- [4. Switch reference](#4-switch-reference)
- [5. Common tasks](#5-common-tasks)
- [6. Pitfalls](#6-pitfalls)
- [7. File map](#7-file-map)

## 1. What one training sample looks like

One **episode** is an ordered list of issues (for example 6 issues from repo A
followed by 6 from repo B). For each issue `k`:

1. **ACT**: the policy solves issue `k` in a sandbox (multi-turn bash), with the
   current memory `M_{k-1}` in its prompt. ACT reward = the benchmark score of
   issue `k`.
2. **WRITE**: the same policy rewrites the memory from `M_{k-1}` and the issue-`k`
   transcript into `M_k`. WRITE reward depends on `CODEBASE_WRITE_REWARD_MODE`
   (see [4.2](#42-write-stream)).

Each episode is rolled out `n_samples_per_prompt` times (default 8). GRPO groups:
- ACT: same episode, same issue position `k`.
- WRITE: same episode, same memory index `k`.

Optional ACT **exploration reward**: a judge LLM scores the memory delta
`M_{k-1} → M_k` (4 dimensions → `explore_score` in [0, 1]). The score is
standardized inside each ACT group and added to the ACT advantage:
`act_adv += beta * explore_adv`. `CODEBASE_ACT_EXPLORE_BETA` sets `beta`.

## 2. Experiments: one script each

Every Codebase Adaptation experiment in the blog has one entry script in
`scripts/arms/`. All entries:
- start from the base Qwen3.5-4B;
- share the co-train recipe, defined once in `scripts/arms/common.sh`;
- set only the switches that make the experiment different.

```bash
cd examples/codebase_adaption
bash scripts/arms/<entry>.sh          # e.g. bash scripts/arms/cotrain.sh
```

| # | Experiment | Entry (`scripts/arms/`) | Switches that differ from co-train | Original run wrapper (`scripts/`) |
|---|---|---|---|---|
| 1 | **co-train** | `cotrain.sh` | — | `train_4b_v3nocurr_explore_gwin_think.sh` |
| 2 | **co-train without exploration** | `cotrain_noexplore.sh` | `CODEBASE_ACT_EXPLORE_BETA=0` (judge never called) | babel-only run, no wrapper in git |
| 3 | **act-only** | `actonly.sh` | `CODEBASE_TRAIN_ACT_ONLY=1`; no `CODEBASE_WRITE_REWARD_MODE`. WRITE still runs and its memory is still used, but WRITE samples are not trained. | `train_4b_v3nocurr_explore_actonly_think.sh` |
| 4 | **act-only without exploration** | `actonly_noexplore.sh` | `CODEBASE_TRAIN_ACT_ONLY=1`; no beta, judge or WRITE reward switches | `train_4b_v3nocurr_actonly_think.sh` |
| 5 | **format-only** | `fmtonly.sh` | `CODEBASE_WRITE_REWARD_MODE=format_only` (WRITE reward = strict format gate only) | `train_4b_v3nocurr_explore_fmtonly_think.sh` |
| 6 | **single-instance** | `single_instance.sh` | One issue per sample, no memory, no WRITE: `CODEBASE_SKIP_WRITE=1`, `CODEBASE_SINGLE_ISSUE_PROMPT=1`, `CODEBASE_PROMPT_DATA=data/swesmith_issues_v3_flat.jsonl`, `CODEBASE_ROLLOUT_BATCH_SIZE=24`, `CODEBASE_SGLANG_CONCURRENCY=2`; no beta, judge or WRITE switches | `train_4b_single_issue_grpo.sh` |
| 7 | **in-context learning + RL** | `icl_rl.sh` | No memory, no WRITE. Finished issues' visible trajectories stay in context and are FIFO-evicted per issue. Switches: `CODEBASE_INNER_SCRIPT=run_codebase_adaption_qwen3.5_4B_icl.sh`, `CODEBASE_ICL_MAX_TOKENS=65536`, `CODEBASE_ICL_RESERVE_TOKENS=32768`, `CODEBASE_SEQ_LEN=65536`, `CODEBASE_CP=4`, `CODEBASE_MAX_TOK_PER_GPU=16384`, `CODEBASE_ACT_EXPLORE_BETA=0`, `CODEBASE_NUM_ROLLOUT=350` | `train_4b_v3nocurr_icl_fifo64k.sh` |
| 8a | **data ablation: curriculum** (6+6, issue order shuffled inside each repo segment) | `data_curriculum.sh` | `CODEBASE_PROMPT_DATA=data/swesmith_episodes_v3_shuf6p6.jsonl`, `CODEBASE_NUM_ROLLOUT=350` | `train_4b_v3nocurr_explore_gwin_think_shuf6p6.sh` |
| 8b | **data ablation: sequence length** (each 6+6 episode split into two 3+3) | `data_seqlen.sh` | `CODEBASE_PROMPT_DATA=data/swesmith_episodes_v3_3p3.jsonl`, `CODEBASE_ROLLOUT_BATCH_SIZE=4` (same issues per step), `CODEBASE_NUM_ROLLOUT=350` | `train_4b_v3nocurr_explore_gwin_think_3p3.sh` |
| 9a | **baseline: CoD** | `cod.sh` | `CODEBASE_WRITE_REWARD_MODE=cod`, `CODEBASE_WRITE_WINDOW=3`, `CODEBASE_COD_FORMAT_PENALTY=0.1`, `CODEBASE_ACT_EXPLORE_BETA=0`, `CODEBASE_KL=0`, `CODEBASE_NUM_ROLLOUT=350`, `CODEBASE_TRAIN_EXTRA_ARGS="--loss-type custom_loss --custom-loss-function-path examples.codebase_adaption.cod_rec_loss.rec_onesided_noIS_policy_loss --eps-clip 0.2 --eps-clip-high 0.2"` | `train_4b_v3nocurr_cod_k3.sh` |
| 9b | **baseline: SkillRise** | `skillrise.sh` | `CODEBASE_WRITE_REWARD_MODE=skillrise`, `CODEBASE_WRITE_WINDOW=3`, `CODEBASE_SKILLRISE_GAMMA=0.6`, `CODEBASE_PROMPT_SET=skillrise`, `CODEBASE_ACT_EXPLORE_BETA=0`, `CODEBASE_KL=0`, `CODEBASE_NUM_ROLLOUT=350`, `CODEBASE_TRAIN_EXTRA_ARGS="--disable-grpo-std-normalization --eps-clip 0.2 --eps-clip-high 0.2"` | `train_4b_v3nocurr_skillrise_k3.sh` |

**How the entries match the original runs.** The original wrappers (last
column) are kept as records of how each run was launched. For each row, the
entry script was checked to produce the same switches as its original wrapper
(stub launcher, full environment diff), on orchard for every row and on babel
for rows 1 and 2. The only differences are run names and output paths.

The co-train recipe in `scripts/arms/common.sh`:

```bash
# rewards
CODEBASE_WRITE_REWARD_MODE=gated_windowed CODEBASE_WRITE_WINDOW=3 CODEBASE_WRITE_FORMAT_BONUS=0.1
CODEBASE_ACT_EXPLORE_BETA=0.3        # judge: gpt-5-mini via api.openai.com, timeout 60, concurrency 64
# prompts and generation
CODEBASE_ACT_THINKING=1 CODEBASE_WRITE_PROMPT_V3=1 CODEBASE_WRITE_THINKING=1 CODEBASE_MULTIBLOCK_FEEDBACK=1
# data
CODEBASE_TRAIN_TASK=swe_smith CODEBASE_TRAIN_DATASET=data/swe_smith/top53.jsonl
CODEBASE_PROMPT_DATA=data/swesmith_episodes_v3_curriculum.jsonl CODEBASE_DROP_ZERO_STD_GROUPS=1
# schedule and scale
CODEBASE_NUM_ROLLOUT=191 CODEBASE_EVAL_INTERVAL=8 CODEBASE_SAVE_INTERVAL=4
CODEBASE_SEQ_LEN=20480 CODEBASE_MAX_TOK_PER_GPU=20480
CODEBASE_MODEL_SCRIPT=qwen3.5-4B.sh CODEBASE_NGPU=8 CODEBASE_TP=2
# infra
CODEBASE_NO_OFFLOAD=1 CODEBASE_SGLANG_RECAPTURE_PATCH=1 CODEBASE_RAY_SUPERVISED=1
CODEBASE_USE_WANDB=1 WANDB_PROJECT=miles-codebase-adaption WANDB_GROUP=swesmith-4b
```

`NUM_ROLLOUT=191` is the first co-train run. The blog's co-train checkpoint
comes from training continued to 400 rollouts; set
`CODEBASE_NUM_ROLLOUT=400` to train that far in one go.

To add an experiment, copy the closest entry, change only the switches you are
testing, and list in `ARM_UNSET` any co-train switch the experiment must run
without.

## 3. How to launch

### Prerequisites

| What | Where / how |
|---|---|
| Node | One node with 8 GPUs (A100 80GB or RTX PRO 6000). On babel, run inside your allocation, e.g. `srun --overlap --jobid=<JOB> --pty bash`. The babel login node does not mount `/data`, so cluster auto-detection fails there. |
| Continual Learning Bench | A checkout of `Racktic/continual-learning-bench` `main` at or after `765a0a9` (SWE-smith task, `data/swe_smith/top53.jsonl`, `CODEBASE_SINGLE_ISSUE_PROMPT`). Point `CLBENCH_ROOT` at it (default `/home/qixinx/continual-learning-bench`). |
| Images, weights, issue SIFs | Paths in `scripts/cluster_babel_env.sh` / `scripts/cluster_orchard_env.sh`: Miles SIF `miles_dev-202606081341.sif`, Qwen3.5-4B HF and torch_dist, 53 SWE-smith issue SIFs. On babel some of these live under `/data/user_data/qixinx` (private); copy them to a readable place and override the variables if you run from another account. |
| W&B key | `WANDB_API_KEY` in the environment or in `~/.wandb.env` |
| Judge key | Needed by every entry with beta > 0 (rows 1, 3, 5, 8a, 8b). Taken from `CODEBASE_JUDGE_API_KEY`, else `OPENAI_API_KEY`, else the `OPENAI_API_KEY` line of `<miles>/.env` (override the file with `CODEBASE_ENV_FILE`). Only that one line is read. |

### Running

```bash
cd /home/qixinx/miles/examples/codebase_adaption
nohup bash scripts/arms/cotrain.sh > /scratch/qixinx/cotrain.console.log 2>&1 &
```

Knobs that work from the command line, for every entry:

| Variable | Effect |
|---|---|
| `CODEBASE_CLUSTER=babel\|orchard` | Override cluster auto-detection (`/data/group_data/rl` → babel, `/project/flame` → orchard) |
| `CODEBASE_RUN_ID` | Run name (default `smith-4b-<entry>`). Checkpoints and trajectories go to `<runs root>/<RUN_ID>/{ckpt,traj}`. |
| `CODEBASE_WANDB_RUN_ID` | Default `<RUN_ID>-<MMDD>`. Pass the old id to resume a W&B run. |
| `CODEBASE_RUNS_ROOT` | Runs root. Default on babel: `/data/group_data/rl/yuxiaoq/qixinx/codebase_adaption_runs`; on orchard: `/tmp/qixinx/runs` (node-local). |
| `SMOKE_ROLLOUTS=N` | Smoke run: N rollouts, no W&B, no eval, save every rollout, run name `<RUN_ID>-smoke` |
| `CODEBASE_DRY_RUN=1` | Print the resolved configuration and exit (no GPU needed) |
| any `CODEBASE_*` switch from [section 4](#4-switch-reference) | Overrides the co-train default. A switch that the entry itself sets (its row in the table above) cannot be overridden. |

A run goes through three layers:

```
scripts/arms/<entry>.sh + common.sh     experiment switches, cluster paths
  └─ launch_codebase_adaption_apptainer[_babel].sh   host side: apptainer exec into the Miles SIF
       └─ run_codebase_adaption_qwen3.5_4B[_icl].sh  inside the SIF: starts Ray, submits train.py
```

Cluster differences live only in `common.sh` and the cluster env files:

| | babel | orchard |
|---|---|---|
| Paths | `scripts/cluster_babel_env.sh` | `scripts/cluster_orchard_env.sh` |
| Launcher | `launch_codebase_adaption_apptainer_babel.sh`: copies the host Apptainer libraries into the SIF so clbench can start the nested issue containers; per-job runtime dir `CODEBASE_APPTAINER_RUNTIME_ROOT` | `launch_codebase_adaption_apptainer.sh`: user-space Apptainer in `/home/qixinx/apps/apptainer` |
| torch_dist reference | persistent under `/data/user_data` | converted onto node-local `/tmp` at start (`scripts/ensure_torch_dist_local.sh`) |
| `CODEBASE_BASELINE_ARTIFACT` | unset (falls back to `data/baseline_merged.json`, so the logged gain equals reward) | SWE-smith pass@k baseline on `/project/flame` |

The baseline only feeds the logged gain metrics. None of these experiments
uses gain in a reward.

### Where things land

| What | Where |
|---|---|
| Checkpoints | `CODEBASE_SAVE_DIR` = `<runs root>/<RUN_ID>/ckpt`. An HF export goes to `<runs root>/<RUN_ID>/hf/iter_<N>`; turn it off with `CODEBASE_SAVE_HF=off`. |
| Trajectories | `CODEBASE_TRAJ_DIR` = `<runs root>/<RUN_ID>/traj`. One JSON per episode under `train/rollout_<N>/` and `eval/…`. |
| Console | wherever your `nohup` redirect points |
| W&B | project `miles-codebase-adaption`, group `swesmith-4b`, run id `CODEBASE_WANDB_RUN_ID` |

## 4. Switch reference

Switches are environment variables read by the inner script or by the rollout
code. All exported variables reach the Ray workers, because `ray start` runs
inside the same shell. Boolean switches accept `1/true/yes/on`. "Default" means
the value when the variable is unset.

### 4.1 Training streams

| Switch | Default | Effect |
|---|---|---|
| `CODEBASE_TRAIN_ACT_ONLY` | off | WRITE still runs and memory is still used, but WRITE samples are removed from the batch and get no reward. Only ACT is trained. |
| `CODEBASE_SKIP_WRITE` | off | No WRITE generation at all. The ACT context is unchanged. With one-issue episodes this becomes plain single-problem GRPO. |
| `CODEBASE_NO_MEMORY` | off | ACT never sees memory. **Eval only**; training raises an error. |
| `CODEBASE_WRITE_MODEL` | unset (shared policy) | Name of a separate model in `--sglang-config`. WRITE calls go to its router. Used by the frozen-writer and decoupled arms. |
| `CODEBASE_TRAIN_ENTRY` | `train.py` | Training entry point. `train_decoupled.py` trains separate ACT and WRITE policies. |
| `CODEBASE_INNER_SCRIPT` | `run_codebase_adaption_qwen3.5_4B.sh` | Inner script run by the launcher. `run_codebase_adaption_qwen3.5_4B_icl.sh` selects the no-memory ICL rollout (`codebase_rollout_icltrain.py`). |

### 4.2 WRITE stream

`CODEBASE_WRITE_REWARD_MODE` sets the reward `R(M_k)` of memory `M_k`.
- `r[j]` is the raw score of issue `j`.
- `fmt_k` is the strict format gate `memory_format_ok`: exactly the two headers
  `### Repository Knowledge` and `### Lessons & Pitfalls`, at least 2 bullets
  each, no prompt echo, and not a verbatim copy of `M_{k-1}`.
- The last memory, which has no issue after it, gets no reward in any mode.

| Mode | `R(M_k)` | Used by |
|---|---|---|
| unset / `delta` | `mean(gain[k+1..k+K']) - mean(gain[k-K'+1..k])`, where `gain = r - baseline` and `K' = codebase_write_improve_k` (YAML, 1) | early runs |
| `downstream` | `r[k+1]` | early ablation |
| `gated_downstream` | `fmt_k * (r[k+1] + bonus)` | v3curr, explore-mbfb era |
| `gated_windowed` | `fmt_k * (mean(r[k+1..k+K]) - mean(r[k-K+1..k]) + bonus)` | **co-train** |
| `format_only` | `fmt_k` (binary) | WRITE format-only, frozen writer, decoupled |
| `cod` | WRITE: mean of a format term and the next K rewards. ACT advantage uses `cod_return = mean(r[k..k+K])`, stored in metadata. | CoD baseline |
| `skillrise` | `sum_{j=1..K} gamma^j * r[k+j]`, no format term | SkillRise baseline |

| Switch | Default | Effect |
|---|---|---|
| `CODEBASE_WRITE_WINDOW` | 3 | `K` for `gated_windowed`, `cod`, `skillrise` |
| `CODEBASE_WRITE_FORMAT_BONUS` | 0.1 | `bonus` for the `gated_*` modes |
| `CODEBASE_COD_FORMAT_PENALTY` | 0.1 | Format term in `cod` |
| `CODEBASE_SKILLRISE_GAMMA` | 0.6 | `gamma` in `skillrise` |
| `CODEBASE_WRITE_PROMPT_V3` | off | v3 WRITE prompt (all current arms set it to 1) |
| `CODEBASE_WRITE_THINKING` | off | WRITE generates a `<think>` block |
| `CODEBASE_PROMPT_SET` | unset | `skillrise` swaps in the SkillRise ACT and WRITE prompts |

### 4.3 ACT stream

| Switch | Default | Effect |
|---|---|---|
| `CODEBASE_ACT_EXPLORE_BETA` | 0 (YAML `codebase_act_explore_beta`) | Exploration-reward weight. `0` disables both the judge calls and the advantage shaping, so no API cost. |
| `CODEBASE_JUDGE_API_KEY` / `_API_BASE` / `_MODEL` / `_TIMEOUT` / `_CONCURRENCY` | — | Judge endpoint for the exploration reward (gpt-5-mini via OpenAI in all arms). Only used when beta > 0. |
| `CODEBASE_ACT_THINKING` | off | ACT generates `<think>` every turn. The trial context becomes an append-only token buffer, so rollout and training see the same tokens. |
| `CODEBASE_MULTIBLOCK_FEEDBACK` | off | When a response has 2+ bash blocks, the feedback states the real reason ("N blocks, exactly one is required") instead of "no complete block found". |
| `CODEBASE_STEP_GRACE` | 0 | The first N steps carry no step penalty. Issue reward = `1 - max(0, turns-1-N)/max_steps`. 0 = official formula. |
| `CODEBASE_SINGLE_ISSUE_PROMPT` | off | Read by clbench (`src/tasks/codebase_adaptation/task.py`). Single-issue prompt wording, used by the single-issue GRPO arm. |
| `CODEBASE_MAX_STEPS_PER_ISSUE` | 40 (YAML) | Environment steps allowed per issue |
| `CODEBASE_NUM_ACTS_CAP` | 0 (no cap) | Truncate each episode to N issues (smoke tests) |
| `CODEBASE_CONTEXT_MAX_TOKENS` / `_RESERVE_TOKENS` | 240000 / 500 | Context budget for the non-thinking FIFO path |
| `CODEBASE_ICL_MAX_TOKENS` / `_RESERVE_TOKENS` | 65536 / 32768 | ICL arm only: evict whole past issues until history + reserve fits |
| `CODEBASE_CMD_MEM_LIMIT_KB` / `CODEBASE_GRADE_MEM_LIMIT_KB` | 0 (off) | `ulimit -v` for agent commands and for grading. Not set on babel A100 nodes: the agent would see `MemoryError`, which changes its feedback. |
| `CODEBASE_CMD_STDOUT_HEAD_BYTES` / `_TAIL_BYTES` | 1 MB / 1 MB | Command output kept for the agent |

### 4.4 Data, groups and filtering

| Switch | Default | Effect |
|---|---|---|
| `CODEBASE_PROMPT_DATA` | `data/swecl_train_episodes.jsonl` | Episode file. The current runs use `data/swesmith_episodes_v3_curriculum.jsonl`. See `data/DATA_FILES.md`. |
| `CODEBASE_TRAIN_TASK` / `CODEBASE_TRAIN_DATASET` | `swe_bench_cl` / YAML | clbench task and dataset that hold the episode's instance ids. Current runs: `swe_smith` / `data/swe_smith/top53.jsonl`. |
| `CODEBASE_BASELINE_ARTIFACT` | `data/baseline_merged.json` | Per-instance baseline reward for `gain = reward - baseline`. Missing ids silently count as 0. On orchard, `scripts/arms/common.sh` points it at the SWE-smith pass@k baseline on `/project/flame`; on babel it is left unset (default). Only the `delta` mode and the gain metrics read it. |
| `CODEBASE_ROLLOUT_SHUFFLE` | 1 | 0 = consume episodes in file order |
| `CODEBASE_ROLLOUT_BATCH_SIZE` | 2 | Episodes per rollout |
| `CODEBASE_N_SAMPLES` | 8 | Rollouts per episode (GRPO group size) |
| `CODEBASE_GLOBAL_BATCH_SIZE` | 16 | Overridden by the dynamic global batch below |
| `CODEBASE_DYNAMIC_GLOBAL_BATCH` | on | Global batch = the number of surviving samples |
| `CODEBASE_DROP_ZERO_STD_GROUPS` | off | Drop groups whose rewards are all equal before training (DAPO-style). If beta > 0, an ACT group with equal task rewards but different `explore_score` is **kept**. Under `cod`, `cod_return` is compared instead of the task reward. |

### 4.5 Optimization and scale

| Switch | Default | Effect |
|---|---|---|
| `CODEBASE_LR` | 1e-6 | Constant LR |
| `CODEBASE_KL` | 0.01 | KL loss coefficient (k1, against the base model) |
| `CODEBASE_TEMP` | 1 | Sampling temperature |
| `CODEBASE_MAX_RESP` | 2500 | Max new tokens per generation turn |
| `CODEBASE_SEQ_LEN` | 32768 | Max packed sample length. Longer samples are tail-truncated. Keep it **equal to `CODEBASE_MAX_TOK_PER_GPU`** (20480 in all thinking arms); see [Pitfalls](#6-pitfalls). |
| `CODEBASE_MAX_TOK_PER_GPU` | 20480 | Dynamic micro-batch cap |
| `CODEBASE_LOGP_CHUNK` | 512 | Log-prob chunk size |
| `CODEBASE_NGPU` / `CODEBASE_TP` / `CODEBASE_CP` | all visible / 2 / 1 | Parallelism (colocated train and rollout) |
| `CODEBASE_MODEL_SCRIPT` | `qwen3.5-9B.sh` | Model spec under `scripts/models/`. Current runs: `qwen3.5-4B.sh`. |
| `CODEBASE_HF_CKPT` / `CODEBASE_TORCH_DIST` | 9B paths | Base HF weights, and the torch_dist reference used for KL |
| `CODEBASE_SGLANG_MEM` | 0.5 | sglang `mem_fraction_static` |
| `CODEBASE_SGLANG_CONCURRENCY` | 512 | Episode concurrency per engine. Lower it for large evals. |
| `CODEBASE_TRAIN_EXTRA_ARGS` | — | Extra raw `train.py` flags (custom loss, `--sglang-config`, resume flags) |

### 4.6 Checkpoints, eval, logging

| Switch | Default | Effect |
|---|---|---|
| `CODEBASE_RUN_ID` | timestamp | Names the run directory |
| `CODEBASE_SAVE_DIR` / `CODEBASE_TRAJ_DIR` | under the run dir | Checkpoints and trajectories |
| `CODEBASE_SAVE_INTERVAL` | 0 (never save) | Save every N rollouts |
| `CODEBASE_SAVE_HF` | `<run>/hf/iter_{rollout_id}` | HF export path on save; `off` disables it |
| `CODEBASE_EVAL_INTERVAL` | 3 | Held-out eval every N rollouts; `0` disables it |
| `CODEBASE_EVAL_PROMPT_DATA` | `data/heldout_episodes.jsonl` | Eval episodes. All arms use the default (codebase 19-issue held-out, fixed orders). |
| `CODEBASE_EVAL_TASK` / `CODEBASE_EVAL_DATASET` | `codebase_adaptation` / — | Eval task. `swe_smith` switches eval to SWE-smith issues from `CODEBASE_EVAL_DATASET` (default `data/swe_smith/pilot.jsonl`); used for pass@k collection. |
| `CODEBASE_N_EVAL_SAMPLES` | 1 | Samples per eval episode |
| `CODEBASE_EVAL_BEFORE_TRAIN` | off | Also eval at rollout 0 (used for checkpoint-only evals) |
| `CODEBASE_USE_WANDB` / `CODEBASE_WANDB_RUN_ID` | off / — | W&B on; the key comes from `~/.wandb.env`. Reusing a run id resumes that W&B run. |

### 4.7 Infrastructure

| Switch | Default | Effect |
|---|---|---|
| `CODEBASE_NO_OFFLOAD` | off | Disable optimizer CPU offload. **All current runs set 1**: the offload path corrupts some fp32 params and breaks full resume (`notes/CKPT_RESUME_BUGS_0715.md`). |
| `CODEBASE_SGLANG_RECAPTURE_PATCH` | off | Bind-mount the sglang patch that recaptures CUDA graphs after weight updates (all current runs set 1) |
| `CODEBASE_MEGATRON_CKPT_PATCH` | off | Megatron dist-ckpt resume patch. Only needed for checkpoints saved with offload. |
| `CODEBASE_RAY_SUPERVISED` | off | Submit the Ray job with `--no-wait`, tail the logs with reconnects, and poll status. The run survives dashboard hiccups. |
| `CODEBASE_TRAIN_ALLOC_CONF` | — | `PYTORCH_CUDA_ALLOC_CONF` for the train actors only. Do not export it globally; it breaks sglang. |
| `CODEBASE_SGLANG_EXTRA_ARGS` | — | Extra sglang engine flags |
| `CODEBASE_OBJECT_STORE_MEM` | 16e9 | Ray object store size |
| `CODEBASE_DIST_TIMEOUT_MIN` | 180 | torch.distributed timeout |
| `CODEBASE_MILES_SIF` / `CODEBASE_PYDEPS` / `CLBENCH_SIF_DIR` | cluster env | Outer image, extra Python deps, issue SIF directory |
| `CODEBASE_APPTAINER_RUNTIME_ROOT` / `CODEBASE_EXTRA_BIND` | babel launcher | Scratch for copied host libraries; one extra bind path |

## 5. Common tasks

**Smoke test.** Any entry, a few rollouts, no W&B, no eval:

```bash
SMOKE_ROLLOUTS=2 bash scripts/arms/cotrain.sh
# shorter still:
SMOKE_ROLLOUTS=1 CODEBASE_NUM_ACTS_CAP=2 CODEBASE_MAX_STEPS_PER_ISSUE=3 bash scripts/arms/cotrain.sh
```

Smoke runs write to `<runs root>/<RUN_ID>-smoke`, so they never touch a real
run's checkpoints. Check the resolved switches first, without a GPU, with
`CODEBASE_DRY_RUN=1 bash scripts/arms/<entry>.sh`.

**Resume.** Rerun the same entry with the same `CODEBASE_RUN_ID` (so the same
`CODEBASE_SAVE_DIR`). Miles loads the latest checkpoint and the dataset state.
Rules:
- Do **not** pass `--start-rollout-id`; Miles infers iteration+1.
- Pass the original `CODEBASE_WANDB_RUN_ID` to continue the same W&B run (the
  default id contains the launch date, so a resume on another day would start
  a new W&B run).
- To train past the original end, raise `CODEBASE_NUM_ROLLOUT`.
- After resuming, check that the first new rollout picks up the right episodes
  by comparing it with the old trajectories.

To restart from weights only (for example a checkpoint from another run), add
`--no-load-optim --no-load-rng --start-rollout-id <N>` via
`CODEBASE_TRAIN_EXTRA_ARGS`; see `train_4b_gwin303_frozenwrite.sh`.

**Eval a checkpoint.** See `notes/HELDOUT_EVAL_RUNBOOK.md` and
`scripts/run_heldout_eval_babel_v2.sh` (held-out long sequences), and
`scripts/agentcl/` (AgentCL protocol). Per-episode eval controls are set in the
eval data's metadata: `no_memory`, `skip_write`, `initial_memory`.

**Export to HF.** `--save-hf` is on by default. For older checkpoints use
`scripts/ckpt_to_hf.sh`.

## 6. Pitfalls

- **OOM in the ref/actor forward.** A sample longer than
  `CODEBASE_MAX_TOK_PER_GPU` but shorter than `CODEBASE_SEQ_LEN` bypasses the
  micro-batch cap and allocates fp32 full-vocab logits (about 11 GiB at 20k
  tokens). Set both to the same value. Do not use `expandable_segments`
  globally; sglang's memory saver refuses it.
- **The exploration judge costs money and can be gamed.** It only sees the
  memory delta. With beta > 0, a missing API key gives zero explore scores,
  and the log prints a `WARNING ... ZERO samples carry explore_score` line.
- **Agent commands can kill the trainer.** Issue sandboxes share the host PID
  namespace. An agent command such as `pkill -9 python3` has killed the Ray
  driver several times. Adding `--pid` to the sandbox args breaks the
  containers. The run supervisor (`CODEBASE_RAY_SUPERVISED=1` plus an external
  restart loop) is the current mitigation.
- **Never edit an entry, `common.sh` or the inner script while a run uses it.** Over NFS, an
  in-place edit can make the running bash exit silently. Copy the file and
  edit the copy.
- **The babel login node does not mount `/data`.** Check checkpoints from a
  compute node.
- **SSL variables from the login shell break HTTPS inside the container.** The
  inner script unsets them; keep that line in any new entry script.

## 7. File map

| File | Role |
|---|---|
| `codebase_rollout.py` | Episode loop: ACT turns in clbench, WRITE, WRITE reward modes, exploration judge calls, trajectory dump |
| `codebase_advantage.py` | Two-stream GRPO advantages, exploration shaping, WRITE reward functions, `memory_format_ok`, CoD/SkillRise returns |
| `codebase_rollout_filter.py` | Zero-std group filter and pre-filter statistics |
| `codebase_judge.py` | Memory-delta exploration judge (4 dimensions → `explore_score`) |
| `codebase_metrics.py` | W&B rollout and eval metrics |
| `prompts.py` | ACT and WRITE prompts (v3, thinking, SkillRise) |
| `schedule.py` | Episode orders, stage labels, baseline loading |
| `codebase_rollout_icltrain.py` / `run_codebase_adaption_qwen3.5_4B_icl.sh` | No-memory ICL training arm |
| `codebase_rollout_icl.py` | Naive ICL rollout used by the mixed-model eval (`scripts/mixmodel/`) |
| `cod_rec_loss.py` | One-sided REC policy loss for the CoD baseline |
| `codebase_config.yaml` | YAML defaults (`--custom-config-path`); env vars override it |
| `run_codebase_adaption_qwen3.5_4B.sh` | Inner script: Ray and `train.py` arguments |
| `launch_codebase_adaption_apptainer.sh` / `_babel.sh` | Host launchers (orchard / babel) |
| `scripts/arms/common.sh` | Co-train recipe, cluster selection, judge key, smoke/dry-run, launch |
| `scripts/arms/<entry>.sh` | One entry per experiment ([section 2](#2-experiments-one-script-each)) |
| `scripts/cluster_{babel,orchard}_env.sh` | Per-cluster paths only (SIF, clbench, weights, issue SIFs, scratch) |
| `scripts/train_4b_*.sh` | Original run wrappers (orchard edition), kept as launch records |
| `patches/` | sglang CUDA-graph recapture and Megatron ckpt-resume patches (bind-mounted) |
| `data/` | Episode files and baselines (`data/DATA_FILES.md`) |
| `notes/` | Design notes, runbooks and analyses (`RUNBOOK.md`, `SWECL_RUN_GUIDE.md`, `RL_HPARAMS_0818.md`, …) |
