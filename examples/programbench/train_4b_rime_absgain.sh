#!/usr/bin/env bash
# Recursive RIME + abs_gain training wrapper on ProgramLab / ProgramBench (Protocol B).
#
# Prerequisites before launching:
#   1. Fill in the WRITE memory prompt in examples/programbench/prompts.py.
#   2. Fill in SYSTEM_PROMPT in examples/programbench/programbench_judge.py (if beta > 0).
#   3. Install ProgramLab tasks into ProgramBench and prepare train/heldout JSONL via make_train_data.py.
#   4. On orchard (no root Docker), set PROGRAMBENCH_DOCKER_EXECUTABLE=pbdocker and ensure pbdocker is on PATH.
set -euo pipefail
PB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CB_DIR="$PB_DIR/../codebase_adaption"

export RAY_task_events_report_interval_ms=0
export RAY_health_check_failure_threshold=10
export RAY_health_check_period_ms=30000
export RAY_grpc_client_keepalive_time_ms=60000
export RAY_grpc_client_keepalive_timeout_ms=30000
export CODEBASE_NO_OFFLOAD=1
export CODEBASE_SGLANG_RECAPTURE_PATCH=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600

# --- RIME + abs_gain rewards ---
export PB_ACT_ADV_MODE="${PB_ACT_ADV_MODE:-abs_gain}"
export PB_ACT_GAIN_SCALE="${PB_ACT_GAIN_SCALE:-3.0}"
export PB_ACT_VALID_NO_IMPROVE="${PB_ACT_VALID_NO_IMPROVE:-0.0}"
export PB_ACT_INVALID_PENALTY="${PB_ACT_INVALID_PENALTY:- -0.3}"
export PB_ACT_INVALID_PENALTY="${PB_ACT_INVALID_PENALTY# }"
export PB_TASK_REWARD="${PB_TASK_REWARD:-gain}"
export PB_IMPLICIT_SUBMIT="${PB_IMPLICIT_SUBMIT:-0}"
export PB_WRITE_WINDOW="${PB_WRITE_WINDOW:-3}"
export PB_WRITE_FORMAT_BONUS="${PB_WRITE_FORMAT_BONUS:-0.1}"
export CODEBASE_ACT_EXPLORE_BETA="${CODEBASE_ACT_EXPLORE_BETA:-0.3}"
export CODEBASE_DROP_ZERO_STD_GROUPS="${CODEBASE_DROP_ZERO_STD_GROUPS:-1}"

# --- Exploration judge ---
if [ -f "/home/qixinx/miles/.env" ]; then
  set -a; source /home/qixinx/miles/.env; set +a
fi
export PB_JUDGE_API_KEY="${PB_JUDGE_API_KEY:-${OPENAI_API_KEY:-}}"
export PB_JUDGE_MODEL="${PB_JUDGE_MODEL:-gpt-5.1}"
export PB_JUDGE_REASONING_EFFORT="${PB_JUDGE_REASONING_EFFORT:-none}"

# --- Recursive episode budget & container limits ---
export PB_TURNS="${PB_TURNS:-6}"
export PB_BUDGET="${PB_BUDGET:-32768}"
export PB_MAX_STEPS="${PB_MAX_STEPS:-60}"
export PB_CMD_TIMEOUT="${PB_CMD_TIMEOUT:-180}"
export PB_CONTAINER_CPUS="${PB_CONTAINER_CPUS:-8}"
export PB_EVAL_CPUS="${PB_EVAL_CPUS:-8}"
export PB_WRITE_MAX_TOKENS="${PB_WRITE_MAX_TOKENS:-8192}"
export PB_ACT_THINKING="${PB_ACT_THINKING:-1}"
export PB_WRITE_THINKING="${PB_WRITE_THINKING:-1}"

# --- Container backend & dataset routing ---
export PROGRAMBENCH_DOCKER_EXECUTABLE="${PROGRAMBENCH_DOCKER_EXECUTABLE:-pbdocker}"
export PROGRAMBENCH_DOCKER_ORG="${PROGRAMBENCH_DOCKER_ORG:-ghcr.io/programlab-agent}"
export PROGRAMBENCH_HF_REPO="${PROGRAMBENCH_HF_REPO:-Program-Lab/ProgramLab-Tests}"

# --- Run & model ---
export CODEBASE_RUN_ID="${CODEBASE_RUN_ID:-programbench-4b-rime-absgain-$(date +%m%d)}"
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT:-200}"
export CODEBASE_EVAL_INTERVAL="${CODEBASE_EVAL_INTERVAL:-8}"
export CODEBASE_SAVE_INTERVAL="${CODEBASE_SAVE_INTERVAL:-4}"
export CODEBASE_SEQ_LEN="${CODEBASE_SEQ_LEN:-$PB_BUDGET}"
export CODEBASE_MAX_TOK_PER_GPU="${CODEBASE_MAX_TOK_PER_GPU:-$PB_BUDGET}"
export CODEBASE_MAX_RESP="${CODEBASE_MAX_RESP:-$PB_BUDGET}"
export CODEBASE_MODEL_SCRIPT="${CODEBASE_MODEL_SCRIPT:-qwen3.5-4B.sh}"
export CODEBASE_PROMPT_DATA="${CODEBASE_PROMPT_DATA:-$PB_DIR/data/train_streams.jsonl}"
export CODEBASE_EVAL_PROMPT_DATA="${CODEBASE_EVAL_PROMPT_DATA:-$PB_DIR/data/heldout_streams.jsonl}"
export CODEBASE_N_EVAL_SAMPLES="${CODEBASE_N_EVAL_SAMPLES:-2}"
export CODEBASE_NGPU="${CODEBASE_NGPU:-8}"
export CODEBASE_TP="${CODEBASE_TP:-2}"
export CODEBASE_CP="${CODEBASE_CP:-1}"

if [ "${SMOKE:-0}" = "1" ]; then
  export CODEBASE_RUN_ID="programbench-smoke-$(date +%m%d-%H%M)"
  export PB_TURNS=2
  export PB_MAX_STEPS=10
  export CODEBASE_NUM_ROLLOUT=2
  export CODEBASE_ROLLOUT_BATCH_SIZE=1
  export CODEBASE_N_SAMPLES=4
  export CODEBASE_GLOBAL_BATCH_SIZE=4
  export CODEBASE_EVAL_INTERVAL=0
  export CODEBASE_SAVE_INTERVAL=0
  export CODEBASE_USE_WANDB=
  export CODEBASE_SAVE_HF=off
fi

echo "=== PROGRAMBENCH RIME RUN=${CODEBASE_RUN_ID} mode=${PB_ACT_ADV_MODE} scale=${PB_ACT_GAIN_SCALE} inv=${PB_ACT_INVALID_PENALTY} ==="
bash "$PB_DIR/run_programbench_qwen3.5_4B.sh"
