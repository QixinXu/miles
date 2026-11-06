#!/usr/bin/env bash
# No-memory ICL arm (2026-11-01, user-specified): control for co-train
# (train_4b_v3nocurr_explore_gwin_think.sh). From the base model; same data,
# curriculum order, thinking, ACT reward, GRPO settings and cadence as co-train.
# The deltas:
#   - Scaffold: no memory, no WRITE. After an instance the model goes straight to
#     the next one; finished instances' visible trajectories (no thinking) stay in
#     context. FIFO at instance boundaries: evict whole instances oldest-first until
#     history + 32k reserve <= 64k (user 2026-11-01: 64k / 32k). Rollout:
#     codebase_rollout_icltrain.py via run_codebase_adaption_qwen3.5_4B_icl.sh.
#   - ACT exploration reward OFF (beta=0): its judge scores memory deltas, and there
#     is no memory here. ACT reward = own task score, as in co-train.
#   - Lengths: a sample = kept history + the current instance, up to ~64k tokens, so
#     SEQ_LEN 20480 -> 65536 with context parallel CP=4 (TP2 x CP4 = 8 GPUs, DP1);
#     max_tokens_per_gpu 16384 x cp 4 = 65536 tokens per micro-batch.
# Smoke test: SMOKE_ROLLOUTS=2 [SMOKE_EVAL=1] bash scripts/train_4b_v3nocurr_icl_fifo64k.sh
# Usage: nohup bash scripts/train_4b_v3nocurr_icl_fifo64k.sh > /tmp/qixinx/smith-4b-v3nocurr-icl-fifo64k.console.log 2>&1 &
set -euo pipefail
SD="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Ray stability mitigation (same as co-train).
export RAY_task_events_report_interval_ms=0
export RAY_health_check_failure_threshold=10
export RAY_health_check_period_ms=30000
export RAY_grpc_client_keepalive_time_ms=60000
export RAY_grpc_client_keepalive_timeout_ms=30000

# --- the experiment: ICL scaffold with FIFO context management ---
export CODEBASE_INNER_SCRIPT="${SD}/run_codebase_adaption_qwen3.5_4B_icl.sh"
export CODEBASE_ICL_MAX_TOKENS=65536
export CODEBASE_ICL_RESERVE_TOKENS=32768
export CODEBASE_ACT_EXPLORE_BETA=0

# --- unchanged from co-train (explore-gwin-think) ---
export CODEBASE_ACT_THINKING=1
export CODEBASE_NO_OFFLOAD=1
export CODEBASE_SGLANG_RECAPTURE_PATCH=1
export CODEBASE_RAY_SUPERVISED=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600

export CODEBASE_TRAIN_TASK=swe_smith
export CODEBASE_TRAIN_DATASET=data/swe_smith/top53.jsonl
# CODEBASE_ROLLOUT_SHUFFLE intentionally NOT set: default 1 = shuffled.
export CODEBASE_DROP_ZERO_STD_GROUPS=1
export CODEBASE_MULTIBLOCK_FEEDBACK=1

export CODEBASE_RUN_ID="smith-4b-v3nocurr-icl-fifo64k"
# Date-stamped, decoupled from RUN_ID: an existing wandb id would resume into the old run.
export CODEBASE_WANDB_RUN_ID="smith-4b-v3nocurr-icl-fifo64k-1101"
export CODEBASE_USE_WANDB=1
export WANDB_PROJECT="miles-codebase-adaption" WANDB_GROUP="swesmith-4b"

export CODEBASE_NUM_ROLLOUT=350
export CODEBASE_EVAL_INTERVAL=8
export CODEBASE_SAVE_INTERVAL=4
export CODEBASE_SEQ_LEN=65536
export CODEBASE_CP=4
export CODEBASE_MAX_TOK_PER_GPU=16384
export CODEBASE_MODEL_SCRIPT="qwen3.5-4B.sh"

# Smoke mode (SMOKE_ROLLOUTS=N): own run dir, no wandb, N rollouts, save every rollout.
if [ -n "${SMOKE_ROLLOUTS:-}" ]; then
  export CODEBASE_RUN_ID="${CODEBASE_RUN_ID}-smoke"
  export CODEBASE_USE_WANDB=
  export CODEBASE_NUM_ROLLOUT="${SMOKE_ROLLOUTS}"
  export CODEBASE_SAVE_INTERVAL=1
  export CODEBASE_EVAL_INTERVAL=0
  # SMOKE_EVAL=1: also run the heldout eval once before the first train step (tests the
  # eval path of codebase_rollout_icltrain).
  if [ -n "${SMOKE_EVAL:-}" ]; then
    export CODEBASE_EVAL_INTERVAL=1000000 CODEBASE_EVAL_BEFORE_TRAIN=1
  fi
fi
NODE_RUN_DIR="/tmp/qixinx/runs/${CODEBASE_RUN_ID}"
export CODEBASE_SAVE_DIR="${NODE_RUN_DIR}/ckpt"
export CODEBASE_TRAJ_DIR="${NODE_RUN_DIR}/traj"
export CODEBASE_TORCH_DIST="/tmp/qixinx/models/Qwen3.5-4B_torch_dist"
mkdir -p "${NODE_RUN_DIR}"

source "${SD}/scripts/cluster_orchard_env.sh"
export CODEBASE_PROMPT_DATA="${SD}/data/swesmith_episodes_v3_curriculum.jsonl"
export CODEBASE_BASELINE_ARTIFACT="/project/flame/qixinx/swe_smith/passk_v1/baseline.json"
export CODEBASE_NGPU=8 CODEBASE_TP=2

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export APPTAINERENV_CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
SCR="${CODEBASE_SCR:-/tmp/qixinx}"
mkdir -p "$SCR/apptainer_tmp" "$SCR/apptainer_cache" "$SCR/tmp"
export APPTAINER_TMPDIR="$SCR/apptainer_tmp" APPTAINER_CACHEDIR="$SCR/apptainer_cache" TMPDIR="$SCR/tmp"
export APPTAINERENV_APPTAINER_TMPDIR="$SCR/apptainer_tmp" APPTAINERENV_APPTAINER_CACHEDIR="$SCR/apptainer_cache" APPTAINERENV_TMPDIR="$SCR/tmp"

bash "${SD}/scripts/ensure_torch_dist_local.sh"

cd "$SD"
echo "=== V3NOCURR ICL-FIFO64K RUN=${CODEBASE_RUN_ID} on $(hostname) (ckpt/traj: ${NODE_RUN_DIR}) ==="
bash ./launch_codebase_adaption_apptainer.sh
