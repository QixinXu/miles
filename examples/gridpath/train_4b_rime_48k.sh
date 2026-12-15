#!/usr/bin/env bash
# RIME on gridpath, Qwen3.5-4B, one babel node (8 GPUs). The RIME settings are those of the codebase
# adaptation run scripts/train_4b_v3nocurr_explore_gwin_think.sh (examples/codebase_adaption):
#   ACT and WRITE trained together (one policy), both thinking; WRITE reward gated_windowed K=3 with
#   format bonus 0.1; ACT exploration shaping beta=0.3 from the gpt-5-mini memory-delta judge (4 dims);
#   zero-std groups dropped; GRPO, lr 1e-6, KL 0.01 (k1), clip 0.2/0.28, 2 prompts x 8 samples per step,
#   seq length 20480, TP 2.
# gridpath-specific (examples/gridpath/gridpath_rollout.py): one stream = one grid for GRIDPATH_TURNS
#   episodes (GRIDPATH_TURNS, default 8); an episode ends only when its context reaches GRIDPATH_BUDGET
#   tokens or GRIDPATH_MAX_SUBMITS submissions are used (or the path reaches the optimum). No call limit; a
#   message without tool calls gets the "keep working" reminder and the episode goes on (user 2026-11-24/25);
#   budget 32k (user 2026-11-25), training sequence length = the budget;
#   WRITE prompt v4; ACT task reward = gain (this episode's increase / (opt - len0)), WRITE windows use the level;
#   streams stopped at the optimum count as virtual 0s in later ACT groups (gridpath_advantage.py); no implicit submit.
# Usage (from the login node, on the held allocation):
#   cd ~/miles && setsid nohup srun --overlap --jobid=<JOB> -n1 --gres=gpu:8 --cpus-per-task=64 --mem=0 \
#     bash examples/gridpath/train_4b_rime.sh > examples/gridpath/logs/train/<RUN_ID>.console.log 2>&1 < /dev/null &
#   SMOKE=1 runs 2 steps on data/smoke_streams.jsonl (1 prompt x 4 samples, 3 episodes, no eval/save/wandb).
set -euo pipefail
GP="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CB="$GP/../codebase_adaption"

export RAY_task_events_report_interval_ms=0
export RAY_health_check_failure_threshold=10
export RAY_health_check_period_ms=30000
export RAY_grpc_client_keepalive_time_ms=60000
export RAY_grpc_client_keepalive_timeout_ms=30000
export CODEBASE_NO_OFFLOAD=1
export CODEBASE_SGLANG_RECAPTURE_PATCH=1
export CODEBASE_RAY_SUPERVISED=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600

# --- RIME rewards ---
export CODEBASE_ACT_EXPLORE_BETA=0.3
export CODEBASE_DROP_ZERO_STD_GROUPS=1
# ACT reward = what the episode added (gain, 0 if the path did not get longer); WRITE windows use the level;
# only explicit submissions count; streams stopped at the optimum join later ACT groups as virtual 0s (user 2026-11-25)
export GRIDPATH_WRITE_WINDOW=3 GRIDPATH_WRITE_FORMAT_BONUS=0.1 GRIDPATH_TASK_REWARD=gain GRIDPATH_IMPLICIT_SUBMIT=0
source "$GP/logs/openai_key.sh"   # exports OPENAI_API_KEY from the one matching line of ~/miles/.env
export GRIDPATH_JUDGE_API_KEY="${OPENAI_API_KEY:?OPENAI_API_KEY missing}"
# GRIDPATH_JUDGE_MODEL 可覆盖(2026-12-12): OpenAI 下线了 gpt-5-mini(404 "has been deprecated"), judge 全失败
# => 没有 explore_score => 零 std 过滤器把 task reward 全相等的 ACT group 全丢 => ACT n=0, 只训 WRITE。
export GRIDPATH_JUDGE_MODEL="${GRIDPATH_JUDGE_MODEL:-gpt-5-mini}" GRIDPATH_JUDGE_TIMEOUT=60 GRIDPATH_JUDGE_CONCURRENCY=64

# --- episode limits ---
export GRIDPATH_TURNS="${GRIDPATH_TURNS:-8}"   # episodes per stream; overrides the turns field of the prompt files
export GRIDPATH_BUDGET="${GRIDPATH_BUDGET:-32768}" GRIDPATH_MAX_SUBMITS="${GRIDPATH_MAX_SUBMITS:-2}"
# no other end condition: call limit and reminder cap set out of reach, generation runs to the last budget token
export GRIDPATH_MAX_CALLS=1000000 GRIDPATH_MAX_NUDGES=1000000 GRIDPATH_MIN_GEN=1
export GRIDPATH_WRITE_PROMPT=v4 GRIDPATH_WRITE_MAX_TOKENS="${GRIDPATH_WRITE_MAX_TOKENS:-16384}" GRIDPATH_WRITE_THINKING=1

# --- run ---
export CODEBASE_RUN_ID="${CODEBASE_RUN_ID:-gridpath-4b-rime-$(date +%m%d)}"
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT:-200}"
export CODEBASE_EVAL_INTERVAL="${CODEBASE_EVAL_INTERVAL:-8}"
export CODEBASE_SAVE_INTERVAL="${CODEBASE_SAVE_INTERVAL:-4}"
export CODEBASE_SEQ_LEN="$GRIDPATH_BUDGET" CODEBASE_MAX_TOK_PER_GPU="${CODEBASE_MAX_TOK_PER_GPU:-$GRIDPATH_BUDGET}" CODEBASE_MAX_RESP="$GRIDPATH_BUDGET"
export CODEBASE_MODEL_SCRIPT=qwen3.5-4B.sh
export CODEBASE_PROMPT_DATA="${CODEBASE_PROMPT_DATA:-$GP/data/train_streams.jsonl}"
export CODEBASE_EVAL_PROMPT_DATA="${CODEBASE_EVAL_PROMPT_DATA:-$GP/data/heldout_streams.jsonl}"
export CODEBASE_N_EVAL_SAMPLES=3
export CODEBASE_SAVE_DIR="${CODEBASE_SAVE_DIR:-/data/group_data/rl/yuxiaoq/qixinx/gridpath_runs/${CODEBASE_RUN_ID}/ckpt}"
export CODEBASE_TRAJ_DIR="/data/user_data/qixinx/gridpath_runs/train/${CODEBASE_RUN_ID}/traj"
export CODEBASE_USE_WANDB="${CODEBASE_USE_WANDB:-1}" WANDB_PROJECT=miles-gridpath WANDB_GROUP=gridpath-4b
export CODEBASE_WANDB_RUN_ID="${CODEBASE_WANDB_RUN_ID:-${CODEBASE_RUN_ID}-$(date +%H%M)}"

if [ "${SMOKE:-0}" = "1" ]; then
  export CODEBASE_RUN_ID="gridpath-4b-smoke-$(date +%m%d-%H%M)"
  export CODEBASE_SAVE_DIR="/data/user_data/qixinx/gridpath_runs/smoke/${CODEBASE_RUN_ID}/ckpt"
  export CODEBASE_TRAJ_DIR="/data/user_data/qixinx/gridpath_runs/smoke/${CODEBASE_RUN_ID}/traj"
  export CODEBASE_PROMPT_DATA="$GP/data/smoke_streams.jsonl" GRIDPATH_TURNS=3
  export CODEBASE_NUM_ROLLOUT=2 CODEBASE_ROLLOUT_BATCH_SIZE=1 CODEBASE_N_SAMPLES=4 CODEBASE_GLOBAL_BATCH_SIZE=4
  export CODEBASE_EVAL_INTERVAL=0 CODEBASE_SAVE_INTERVAL=0 CODEBASE_USE_WANDB=
  export CODEBASE_SAVE_HF=off
fi
# PROBE=1: the real step shape (2 prompts x 8 samples, GRIDPATH_TURNS episodes) for one rollout + train step, to
# check memory and step time; no eval/save/wandb
if [ "${PROBE:-0}" = "1" ]; then
  export CODEBASE_RUN_ID="gridpath-4b-probe-$(date +%m%d-%H%M)"
  export CODEBASE_SAVE_DIR="/data/user_data/qixinx/gridpath_runs/smoke/${CODEBASE_RUN_ID}/ckpt"
  export CODEBASE_TRAJ_DIR="/data/user_data/qixinx/gridpath_runs/smoke/${CODEBASE_RUN_ID}/traj"
  export CODEBASE_NUM_ROLLOUT=1 CODEBASE_EVAL_INTERVAL=0 CODEBASE_SAVE_INTERVAL=0 CODEBASE_USE_WANDB= CODEBASE_SAVE_HF=off
fi

export CODEBASE_NGPU=8 CODEBASE_TP="${CODEBASE_TP:-2}"
source "$CB/scripts/cluster_babel_env.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export APPTAINERENV_CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
SCR="${CODEBASE_SCR:-/scratch/qixinx}"
mkdir -p "$SCR/apptainer_tmp" "$SCR/apptainer_cache" "$SCR/tmp" "$GP/logs/train"
export APPTAINER_TMPDIR="$SCR/apptainer_tmp" APPTAINER_CACHEDIR="$SCR/apptainer_cache" TMPDIR="$SCR/tmp"
export APPTAINERENV_APPTAINER_TMPDIR="$SCR/apptainer_tmp" APPTAINERENV_APPTAINER_CACHEDIR="$SCR/apptainer_cache" APPTAINERENV_TMPDIR="$SCR/tmp"

echo "=== GRIDPATH RIME RUN=${CODEBASE_RUN_ID} on $(hostname) (ckpt ${CODEBASE_SAVE_DIR}, traj ${CODEBASE_TRAJ_DIR}) ==="
cd "$CB"
CODEBASE_INNER_SCRIPT="$GP/run_gridpath_qwen3.5_4B.sh" bash ./launch_codebase_adaption_apptainer.sh
