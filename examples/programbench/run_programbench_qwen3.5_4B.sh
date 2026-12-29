#!/bin/bash
# Recursive RIME on ProgramBench / ProgramLab (Protocol B + abs_gain), Qwen3.5-4B / 9B.
# Mirrors examples/gridpath/run_gridpath_qwen3.5_4B.sh with ProgramBench-specific hooks:
#   - generate:      examples.programbench.programbench_rollout.generate
#   - advantage:     examples.programbench.programbench_advantage.reward_post_process
#   - filter:        examples.programbench.programbench_rollout_filter.generate_rollout
#   - metrics:       examples.programbench.programbench_metrics.log_{eval_,}rollout_data
set -ex

# Avoid host RHEL9 SSL env vars leaking into the Ubuntu container.
unset SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE REQUESTS_CA_BUNDLE NODE_EXTRA_CA_CERTS GIT_SSL_CAINFO PIP_CERT

NGPU="${CODEBASE_NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=4
TP="${CODEBASE_TP:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU-1)))}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

ray stop --force 2>/dev/null || true; sleep 2

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
MILES_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
cd "${MILES_DIR}"

export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"
export SSL_CERT_DIR="${SSL_CERT_DIR:-/etc/ssl/certs}"
PB_DIR="${MILES_DIR}/examples/programbench"

source "${MILES_DIR}/scripts/models/${CODEBASE_MODEL_SCRIPT:-qwen3.5-4B.sh}"

: "${CODEBASE_HF_CKPT:?Set CODEBASE_HF_CKPT to the local HuggingFace model directory}"
: "${CODEBASE_TORCH_DIST:?Set CODEBASE_TORCH_DIST to the Megatron torch_dist checkpoint directory}"
CKPT="${CODEBASE_HF_CKPT}"
TORCH_DIST="${CODEBASE_TORCH_DIST}"
RUN_ID="${CODEBASE_RUN_ID:-programbench-rime-$(date +%Y%m%d-%H%M%S)}"
SAVE_DIR="${CODEBASE_SAVE_DIR:-${PB_DIR}/runs/${RUN_ID}/ckpt}"
CODEBASE_RUN_DIR="${PB_DIR}/logs/train/${RUN_ID}"
CODEBASE_TRAJ_DIR="${CODEBASE_TRAJ_DIR:-${PB_DIR}/runs/${RUN_ID}/traj}"
mkdir -p "${SAVE_DIR}" "${CODEBASE_TRAJ_DIR}" "${CODEBASE_RUN_DIR}"
echo "=== ProgramBench RIME run id=${RUN_ID}  traj -> ${CODEBASE_TRAJ_DIR} ==="

set +x
if [ -z "${WANDB_API_KEY:-}" ] && [ -f "${HOME}/.wandb.env" ]; then
  set -a
  . "${HOME}/.wandb.env"
  set +a
fi
WANDB_ARGS=()
if [ -n "${CODEBASE_USE_WANDB:-}" ] && [ -n "${WANDB_API_KEY:-}" ]; then
  WANDB_ARGS=(
    --use-wandb
    --wandb-project "${WANDB_PROJECT:-miles-programbench}"
    --wandb-group "${WANDB_GROUP:-programbench-qwen3.5-4B}"
    --disable-wandb-random-suffix
  )
  if [ -n "${CODEBASE_WANDB_RUN_ID:-}" ]; then
    WANDB_ARGS+=(--wandb-run-id "${CODEBASE_WANDB_RUN_ID}")
  fi
  if [ -n "${WANDB_TEAM:-}" ]; then
    WANDB_ARGS+=(--wandb-team "${WANDB_TEAM}")
  fi
  if [ -n "${WANDB_MODE:-}" ]; then
    WANDB_ARGS+=(--wandb-mode "${WANDB_MODE}")
  fi
else
  WANDB_API_KEY=""
fi
set -x

CKPT_ARGS=(
  --hf-checkpoint ${CKPT}
  --load ${SAVE_DIR}
  --save ${SAVE_DIR}
)
SAVE_HF_DEFAULT="${SAVE_DIR%/ckpt}/hf/iter_{rollout_id}"
CODEBASE_SAVE_HF="${CODEBASE_SAVE_HF:-${SAVE_HF_DEFAULT}}"
case "${CODEBASE_SAVE_HF}" in
  ""|0|none|None|false|False|off|Off) ;;
  *) CKPT_ARGS+=(--save-hf "${CODEBASE_SAVE_HF}") ;;
esac
case "${CODEBASE_SAVE_INTERVAL:-0}" in
  ""|0|none|None|false|False|off|Off)
    export MILES_DISABLE_FINAL_SAVE=1
    CKPT_ARGS+=(--save-interval 1000000000)
    ;;
  *)
    CKPT_ARGS+=(--save-interval "${CODEBASE_SAVE_INTERVAL}")
    ;;
esac

if [[ -n "${CODEBASE_TRAIN_ALLOC_CONF:-}" ]]; then
  TRAIN_ENV_VARS_ARG=(--train-env-vars "{\"PYTORCH_CUDA_ALLOC_CONF\":\"${CODEBASE_TRAIN_ALLOC_CONF}\"}")
else
  TRAIN_ENV_VARS_ARG=()
fi

if [[ "${CODEBASE_ROLLOUT_SHUFFLE:-1}" == "1" ]]; then
  ROLLOUT_SHUFFLE_ARG="--rollout-shuffle"
else
  ROLLOUT_SHUFFLE_ARG=""
fi

ROLLOUT_ARGS=(
  --prompt-data ${CODEBASE_PROMPT_DATA:-${PB_DIR}/data/train_streams.jsonl}
  --input-key prompt
  --metadata-key metadata
  ${ROLLOUT_SHUFFLE_ARG}
  --num-rollout ${CODEBASE_NUM_ROLLOUT:-200}
  --rollout-batch-size ${CODEBASE_ROLLOUT_BATCH_SIZE:-2}
  --n-samples-per-prompt ${CODEBASE_N_SAMPLES:-8}
  --rollout-max-response-len ${CODEBASE_MAX_RESP:-32768}
  --rollout-temperature ${CODEBASE_TEMP:-1}
  --rollout-top-p ${CODEBASE_TOP_P:-0.95}
  --rollout-top-k ${CODEBASE_TOP_K:-20}
  --global-batch-size ${CODEBASE_GLOBAL_BATCH_SIZE:-16}
  --balance-data
  --log-multi-turn
)
case "${CODEBASE_DYNAMIC_GLOBAL_BATCH:-1}" in
  ""|0|none|None|false|False|off|Off) ;;
  *) ROLLOUT_ARGS+=(--use-dynamic-global-batch-size) ;;
esac

CUSTOM_ARGS=(
  --custom-generate-function-path examples.programbench.programbench_rollout.generate
  --custom-reward-post-process-path examples.programbench.programbench_advantage.reward_post_process
  --custom-rollout-log-function-path examples.programbench.programbench_metrics.log_rollout_data
  --custom-eval-rollout-log-function-path examples.programbench.programbench_metrics.log_eval_rollout_data
)
if [[ "${CODEBASE_DROP_ZERO_STD_GROUPS:-1}" == "1" ]]; then
  CUSTOM_ARGS+=(--rollout-function-path examples.programbench.programbench_rollout_filter.generate_rollout)
fi

EVAL_ARGS=()
case "${CODEBASE_EVAL_INTERVAL:-0}" in
  ""|0|none|None|false|False|off|Off) ;;
  *)
    EVAL_ARGS=(
      --eval-interval ${CODEBASE_EVAL_INTERVAL}
      --eval-prompt-data heldout ${CODEBASE_EVAL_PROMPT_DATA:-${PB_DIR}/data/heldout_streams.jsonl}
      --n-samples-per-eval-prompt ${CODEBASE_N_EVAL_SAMPLES:-1}
    )
    if [[ "${CODEBASE_EVAL_BEFORE_TRAIN:-0}" != "1" ]]; then
      EVAL_ARGS+=(--skip-eval-before-train)
    fi
    ;;
esac

GRPO_ARGS=(
  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef ${CODEBASE_KL:-0.01}
  --kl-loss-type k1
  --ref-load ${TORCH_DIST}
  --kl-coef 0.00
  --entropy-coef 0.00
  --eps-clip 0.2
  --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr ${CODEBASE_LR:-1e-6}
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
)
if [[ "${CODEBASE_NO_OFFLOAD:-1}" != "1" ]]; then
  OPTIMIZER_ARGS+=(
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
  )
fi

PERF_ARGS=(
  --tensor-model-parallel-size ${TP}
  --pipeline-model-parallel-size 1
  --context-parallel-size ${CODEBASE_CP:-1}
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --sequence-parallel
  --accumulate-allreduce-grads-in-fp32
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --seq-length ${CODEBASE_SEQ_LEN:-32768}
  --max-position-embeddings ${CODEBASE_SEQ_LEN:-32768}
  --max-tokens-per-gpu ${CODEBASE_MAX_TOK_PER_GPU:-32768}
  --log-probs-chunk-size ${CODEBASE_LOGP_CHUNK:-512}
)

MEGATRON_ARGS=(
  --train-backend megatron
  --distributed-timeout-minutes ${CODEBASE_DIST_TIMEOUT_MIN:-180}
  --attention-backend flash
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --attention-softmax-in-fp32
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static ${CODEBASE_SGLANG_MEM:-0.5}
  --sglang-server-concurrency ${CODEBASE_SGLANG_CONCURRENCY:-512}
)
if [ -n "${CODEBASE_SGLANG_EXTRA_ARGS:-}" ]; then
  SGLANG_ARGS+=(${CODEBASE_SGLANG_EXTRA_ARGS})
fi

MISC_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node ${NGPU}
  --rollout-num-gpus ${NGPU}
  --colocate
)

ray start --head --num-gpus="${NGPU}" --disable-usage-stats --object-store-memory ${CODEBASE_OBJECT_STORE_MEM:-16000000000}

RAY_JOB_ARGS=()
if [ -n "${CODEBASE_RAY_NO_WAIT:-}" ]; then
  RAY_JOB_ARGS+=(--no-wait)
fi

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MILES_DIR}:${PYTHONPATH:-}\",
    \"PATH\": \"${PATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"${CUDA_DEVICE_MAX_CONNECTIONS}\",
    \"PROGRAMBENCH_DOCKER_EXECUTABLE\": \"${PROGRAMBENCH_DOCKER_EXECUTABLE:-docker}\",
    \"PBDOCKER_PROXY_SOCK\": \"${PBDOCKER_PROXY_SOCK:-}\",
    \"PBDOCKER_ROOT\": \"${PBDOCKER_ROOT:-}\",
    \"PROGRAMBENCH_DOCKER_ORG\": \"${PROGRAMBENCH_DOCKER_ORG:-ghcr.io/programlab-agent}\",
    \"PROGRAMBENCH_HF_REPO\": \"${PROGRAMBENCH_HF_REPO:-Program-Lab/ProgramLab-Tests}\",
    \"HF_HOME\": \"${HF_HOME:-}\",
    \"HF_TOKEN\": \"${HF_TOKEN:-}\",
    \"TMPDIR\": \"${TMPDIR:-/tmp}\",
    \"PB_TURNS\": \"${PB_TURNS:-8}\",
    \"PB_BUDGET\": \"${PB_BUDGET:-32768}\",
    \"PB_MIN_GEN\": \"${PB_MIN_GEN:-256}\",
    \"PB_MAX_STEPS\": \"${PB_MAX_STEPS:-0}\",
    \"PB_CMD_TIMEOUT\": \"${PB_CMD_TIMEOUT:-180}\",
    \"PB_CONTAINER_CPUS\": \"${PB_CONTAINER_CPUS:-8}\",
    \"PB_EVAL_CPUS\": \"${PB_EVAL_CPUS:-8}\",
    \"PB_EVAL_BRANCH_WORKERS\": \"${PB_EVAL_BRANCH_WORKERS:-1}\",
    \"PB_EVAL_BRANCH_RETRIES\": \"${PB_EVAL_BRANCH_RETRIES:-1}\",
    \"PB_CONTAINER_MEMORY\": \"${PB_CONTAINER_MEMORY:-}\",
    \"PB_CONTAINER_USER\": \"${PB_CONTAINER_USER:-}\",
    \"PB_USE_TOOLS\": \"${PB_USE_TOOLS:-1}\",
    \"PB_ACT_THINKING\": \"${PB_ACT_THINKING:-1}\",
    \"PB_WRITE_THINKING\": \"${PB_WRITE_THINKING:-1}\",
    \"PB_REASONING_EFFORT\": \"${PB_REASONING_EFFORT:-}\",
    \"PB_DISABLE_RERUNFAILURES\": \"${PB_DISABLE_RERUNFAILURES:-1}\",
    \"PB_WRITE_MAX_TOKENS\": \"${PB_WRITE_MAX_TOKENS:-25600}\",
    \"PB_TASK_REWARD\": \"${PB_TASK_REWARD:-gain}\",
    \"PB_IMPLICIT_SUBMIT\": \"${PB_IMPLICIT_SUBMIT:-0}\",
    \"PB_WRITE_WINDOW\": \"${PB_WRITE_WINDOW:-3}\",
    \"PB_WRITE_FORMAT_BONUS\": \"${PB_WRITE_FORMAT_BONUS:-0.1}\",
    \"PB_TRAIN_ACT_ONLY\": \"${PB_TRAIN_ACT_ONLY:-0}\",
    \"CODEBASE_TRAIN_ACT_ONLY\": \"${CODEBASE_TRAIN_ACT_ONLY:-${PB_TRAIN_ACT_ONLY:-0}}\",
    \"PB_OBS_MAX_CHARS\": \"${PB_OBS_MAX_CHARS:-10000}\",
    \"PB_ACT_ADV_MODE\": \"${PB_ACT_ADV_MODE:-abs_gain}\",
    \"PB_ACT_GAIN_SCALE\": \"${PB_ACT_GAIN_SCALE:-3.0}\",
    \"PB_ACT_VALID_NO_IMPROVE\": \"${PB_ACT_VALID_NO_IMPROVE:-0.0}\",
    \"PB_ACT_INVALID_PENALTY\": \"${PB_ACT_INVALID_PENALTY:--0.3}\",
    \"PB_TRAJ_DIR\": \"${CODEBASE_TRAJ_DIR}\",
    \"PB_WORK_TMPDIR\": \"${PB_WORK_TMPDIR:-}\",
    \"PB_JUDGE_API_KEY\": \"${PB_JUDGE_API_KEY:-}\",
    \"PB_JUDGE_API_BASE\": \"${PB_JUDGE_API_BASE:-https://api.openai.com/v1}\",
    \"PB_JUDGE_MODEL\": \"${PB_JUDGE_MODEL:-gpt-5.1}\",
    \"PB_JUDGE_REASONING_EFFORT\": \"${PB_JUDGE_REASONING_EFFORT:-none}\",
    \"PB_JUDGE_TIMEOUT\": \"${PB_JUDGE_TIMEOUT:-60}\",
    \"PB_JUDGE_CONCURRENCY\": \"${PB_JUDGE_CONCURRENCY:-64}\",
    \"CODEBASE_ACT_EXPLORE_BETA\": \"${CODEBASE_ACT_EXPLORE_BETA:-0.3}\",
    \"CODEBASE_DROP_ZERO_STD_GROUPS\": \"${CODEBASE_DROP_ZERO_STD_GROUPS:-1}\",
    \"PYTHONDONTWRITEBYTECODE\": \"1\",
    \"MILES_DISABLE_FINAL_SAVE\": \"${MILES_DISABLE_FINAL_SAVE:-}\",
    \"TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC\": \"${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-3600}\",
    \"WANDB_API_KEY\": \"${WANDB_API_KEY}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
  "${RAY_JOB_ARGS[@]}" \
  --runtime-env-json "${RUNTIME_ENV_JSON}" \
  -- python3 "${MILES_DIR}/train.py" \
  ${MODEL_ARGS[@]} \
  ${CKPT_ARGS[@]} \
  ${ROLLOUT_ARGS[@]} \
  ${CUSTOM_ARGS[@]} \
  ${EVAL_ARGS[@]} \
  ${GRPO_ARGS[@]} \
  ${OPTIMIZER_ARGS[@]} \
  ${PERF_ARGS[@]} \
  ${MEGATRON_ARGS[@]} \
  ${SGLANG_ARGS[@]} \
  ${MISC_ARGS[@]} \
  ${TRAIN_ENV_VARS_ARG[@]+"${TRAIN_ENV_VARS_ARG[@]}"} \
  ${WANDB_ARGS[@]} \
  ${CODEBASE_TRAIN_EXTRA_ARGS:-}
