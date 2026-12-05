# Shared launcher for the Codebase Adaptation experiment arms (sourced, not executed).
#
# Each arm script in this directory sets ONLY the switches that differ from co-train,
# then sources this file. Every value below is a default: anything already present in
# the environment (from the arm script or from the caller) wins. A variable that an
# arm sets to the empty string stays empty, which the code treats the same as unset.
#
# The defaults reproduce the co-train wrapper scripts/train_4b_v3nocurr_explore_gwin_think.sh
# (orchard) and scripts/train_4b_v3nocurr_explore_gwin_think_babel.sh (babel).
#
# Caller-facing knobs (all optional):
#   CODEBASE_CLUSTER   babel | orchard   (default: auto-detect from /data/group_data or /project/flame)
#   CODEBASE_RUN_ID    run name; ckpt/traj go to <runs root>/<RUN_ID>   (default: smith-4b-<ARM>)
#   CODEBASE_WANDB_RUN_ID                                               (default: <RUN_ID>-<MMDD>)
#   SMOKE_ROLLOUTS=N   short smoke run: N rollouts, no W&B, no eval, save every rollout,
#                      separate run dir (<RUN_ID>-smoke)
#   CODEBASE_DRY_RUN=1 print the resolved configuration and exit without launching
set -euo pipefail

: "${ARM:?arm scripts must set ARM before sourcing common.sh}"
SD="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"   # examples/codebase_adaption

# ---------------------------------------------------------------- cluster
if [ -z "${CODEBASE_CLUSTER:-}" ]; then
  if [ -d /data/group_data/rl ]; then CODEBASE_CLUSTER=babel
  elif [ -d /project/flame ]; then CODEBASE_CLUSTER=orchard
  else
    echo "[arms] cannot detect the cluster; set CODEBASE_CLUSTER=babel or orchard" >&2; exit 1
  fi
fi
case "${CODEBASE_CLUSTER}" in babel|orchard) ;; *)
  echo "[arms] CODEBASE_CLUSTER must be babel or orchard, got '${CODEBASE_CLUSTER}'" >&2; exit 1 ;;
esac
export CODEBASE_CLUSTER

# ---------------------------------------------------------------- Ray / NCCL stability (ops only)
export RAY_task_events_report_interval_ms="${RAY_task_events_report_interval_ms-0}"
export RAY_health_check_failure_threshold="${RAY_health_check_failure_threshold-10}"
export RAY_health_check_period_ms="${RAY_health_check_period_ms-30000}"
export RAY_grpc_client_keepalive_time_ms="${RAY_grpc_client_keepalive_time_ms-60000}"
export RAY_grpc_client_keepalive_timeout_ms="${RAY_grpc_client_keepalive_timeout_ms-30000}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC-3600}"

# ---------------------------------------------------------------- co-train recipe: rewards
export CODEBASE_WRITE_REWARD_MODE="${CODEBASE_WRITE_REWARD_MODE-gated_windowed}"
export CODEBASE_WRITE_WINDOW="${CODEBASE_WRITE_WINDOW-3}"
export CODEBASE_WRITE_FORMAT_BONUS="${CODEBASE_WRITE_FORMAT_BONUS-0.1}"
export CODEBASE_ACT_EXPLORE_BETA="${CODEBASE_ACT_EXPLORE_BETA-0.3}"

# ---------------------------------------------------------------- co-train recipe: prompts / generation
export CODEBASE_ACT_THINKING="${CODEBASE_ACT_THINKING-1}"
export CODEBASE_WRITE_PROMPT_V3="${CODEBASE_WRITE_PROMPT_V3-1}"
export CODEBASE_WRITE_THINKING="${CODEBASE_WRITE_THINKING-1}"
export CODEBASE_MULTIBLOCK_FEEDBACK="${CODEBASE_MULTIBLOCK_FEEDBACK-1}"

# ---------------------------------------------------------------- co-train recipe: data
export CODEBASE_TRAIN_TASK="${CODEBASE_TRAIN_TASK-swe_smith}"
export CODEBASE_TRAIN_DATASET="${CODEBASE_TRAIN_DATASET-data/swe_smith/top53.jsonl}"
export CODEBASE_PROMPT_DATA="${CODEBASE_PROMPT_DATA-${SD}/data/swesmith_episodes_v3_curriculum.jsonl}"
export CODEBASE_DROP_ZERO_STD_GROUPS="${CODEBASE_DROP_ZERO_STD_GROUPS-1}"

# ---------------------------------------------------------------- co-train recipe: schedule / scale
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT-191}"
export CODEBASE_EVAL_INTERVAL="${CODEBASE_EVAL_INTERVAL-8}"
export CODEBASE_SAVE_INTERVAL="${CODEBASE_SAVE_INTERVAL-4}"
# Keep SEQ_LEN == MAX_TOK_PER_GPU: a sample between the two bypasses the micro-batch cap and OOMs.
export CODEBASE_SEQ_LEN="${CODEBASE_SEQ_LEN-20480}"
export CODEBASE_MAX_TOK_PER_GPU="${CODEBASE_MAX_TOK_PER_GPU-20480}"
export CODEBASE_MODEL_SCRIPT="${CODEBASE_MODEL_SCRIPT-qwen3.5-4B.sh}"
export CODEBASE_NGPU="${CODEBASE_NGPU-8}"
export CODEBASE_TP="${CODEBASE_TP-2}"

# ---------------------------------------------------------------- infra
export CODEBASE_NO_OFFLOAD="${CODEBASE_NO_OFFLOAD-1}"
export CODEBASE_SGLANG_RECAPTURE_PATCH="${CODEBASE_SGLANG_RECAPTURE_PATCH-1}"
export CODEBASE_RAY_SUPERVISED="${CODEBASE_RAY_SUPERVISED-1}"

# Arm-specific removals: switches the arm runs without (e.g. act-only has no WRITE reward mode).
for _v in ${ARM_UNSET:-}; do unset "${_v}"; done
unset _v

# ---------------------------------------------------------------- exploration judge
# Only needed when beta > 0. The key comes from CODEBASE_JUDGE_API_KEY, else OPENAI_API_KEY,
# else the OPENAI_API_KEY line of ${CODEBASE_ENV_FILE:-<miles>/.env} (only that line is read).
_beta_on="$(awk -v b="${CODEBASE_ACT_EXPLORE_BETA:-0}" 'BEGIN { print ((b + 0) > 0) ? 1 : 0 }')"
if [ "${_beta_on}" = "1" ]; then
  if [ -z "${CODEBASE_JUDGE_API_KEY:-}" ]; then
    if [ -z "${OPENAI_API_KEY:-}" ]; then
      _env_file="${CODEBASE_ENV_FILE:-$(cd -- "${SD}/../.." && pwd)/.env}"
      if [ -f "${_env_file}" ]; then
        OPENAI_API_KEY="$(grep -m1 -E '^(export +)?OPENAI_API_KEY=' "${_env_file}" | sed -E 's/^(export +)?OPENAI_API_KEY=//; s/^["'\'']//; s/["'\'']$//' || true)"
      fi
    fi
    [ -n "${OPENAI_API_KEY:-}" ] || { echo "[arms] beta=${CODEBASE_ACT_EXPLORE_BETA} needs a judge key: set CODEBASE_JUDGE_API_KEY or OPENAI_API_KEY, or put OPENAI_API_KEY in ${_env_file:-.env}" >&2; exit 1; }
    export CODEBASE_JUDGE_API_KEY="${OPENAI_API_KEY}"
  fi
  export CODEBASE_JUDGE_API_BASE="${CODEBASE_JUDGE_API_BASE-https://api.openai.com/v1}"
  export CODEBASE_JUDGE_MODEL="${CODEBASE_JUDGE_MODEL-gpt-5-mini}"
  export CODEBASE_JUDGE_TIMEOUT="${CODEBASE_JUDGE_TIMEOUT-60}"
  export CODEBASE_JUDGE_CONCURRENCY="${CODEBASE_JUDGE_CONCURRENCY-64}"
fi
unset _beta_on _env_file

# ---------------------------------------------------------------- run identity, W&B, smoke mode
export CODEBASE_RUN_ID="${CODEBASE_RUN_ID:-smith-4b-${ARM}}"
export CODEBASE_USE_WANDB="${CODEBASE_USE_WANDB-1}"
export WANDB_PROJECT="${WANDB_PROJECT-miles-codebase-adaption}"
export WANDB_GROUP="${WANDB_GROUP-swesmith-4b}"
if [ -n "${SMOKE_ROLLOUTS:-}" ]; then
  export CODEBASE_RUN_ID="${CODEBASE_RUN_ID}-smoke"
  export CODEBASE_USE_WANDB=
  export CODEBASE_NUM_ROLLOUT="${SMOKE_ROLLOUTS}"
  export CODEBASE_SAVE_INTERVAL=1
  export CODEBASE_EVAL_INTERVAL=0
fi
# A new date-stamped id per launch day; reuse the same id explicitly to resume a W&B run.
export CODEBASE_WANDB_RUN_ID="${CODEBASE_WANDB_RUN_ID:-${CODEBASE_RUN_ID}-$(date +%m%d)}"

# ---------------------------------------------------------------- cluster paths
if [ "${CODEBASE_CLUSTER}" = "babel" ]; then
  RUNS_ROOT="${CODEBASE_RUNS_ROOT:-/data/group_data/rl/yuxiaoq/qixinx/codebase_adaption_runs}"
  # Runtime root for the copied host Apptainer libs; one per job so concurrent runs do not clash.
  export CODEBASE_APPTAINER_RUNTIME_ROOT="${CODEBASE_APPTAINER_RUNTIME_ROOT:-/tmp/cb-${ARM}-${SLURM_JOB_ID:-$$}}"
  LAUNCHER="${SD}/launch_codebase_adaption_apptainer_babel.sh"
else
  RUNS_ROOT="${CODEBASE_RUNS_ROOT:-/tmp/qixinx/runs}"   # orchard: node-local disk (no shared big disk)
  export CODEBASE_TORCH_DIST="${CODEBASE_TORCH_DIST:-/tmp/qixinx/models/Qwen3.5-4B_torch_dist}"
  export CODEBASE_BASELINE_ARTIFACT="${CODEBASE_BASELINE_ARTIFACT:-/project/flame/qixinx/swe_smith/passk_v1/baseline.json}"
  LAUNCHER="${SD}/launch_codebase_adaption_apptainer.sh"
fi
NODE_RUN_DIR="${RUNS_ROOT}/${CODEBASE_RUN_ID}"
export CODEBASE_SAVE_DIR="${CODEBASE_SAVE_DIR:-${NODE_RUN_DIR}/ckpt}"
export CODEBASE_TRAJ_DIR="${CODEBASE_TRAJ_DIR:-${NODE_RUN_DIR}/traj}"
# Cluster path set (SIF, clbench, issue SIFs, HF / torch_dist weights, scratch). Uses ${VAR:-default},
# so anything exported above or by the caller wins.
source "${SD}/scripts/cluster_${CODEBASE_CLUSTER}_env.sh"
# babel leaves CODEBASE_BASELINE_ARTIFACT unset (the run script falls back to data/baseline_merged.json).
# It only feeds the gain metrics; none of these arms uses gain in a reward.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((CODEBASE_NGPU-1)))}"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
SCR="${CODEBASE_SCR:-/tmp/qixinx}"
export APPTAINER_TMPDIR="$SCR/apptainer_tmp" APPTAINER_CACHEDIR="$SCR/apptainer_cache" TMPDIR="$SCR/tmp"
export APPTAINERENV_APPTAINER_TMPDIR="$SCR/apptainer_tmp" APPTAINERENV_APPTAINER_CACHEDIR="$SCR/apptainer_cache" APPTAINERENV_TMPDIR="$SCR/tmp"

# ---------------------------------------------------------------- dry run / launch
if [ -n "${CODEBASE_DRY_RUN:-}" ]; then
  echo "[arms] ARM=${ARM} CLUSTER=${CODEBASE_CLUSTER} LAUNCHER=$(basename "${LAUNCHER}")"
  env | grep -E '^(CODEBASE_|WANDB_PROJECT|WANDB_GROUP|RAY_|TORCH_NCCL|APPTAINER|APPTAINERENV_|CUDA_VISIBLE|CLBENCH_|TMPDIR)' \
      | sed -E 's/^(CODEBASE_JUDGE_API_KEY)=.+/\1=<set>/' | sort
  exit 0
fi

mkdir -p "${NODE_RUN_DIR}" "$SCR/apptainer_tmp" "$SCR/apptainer_cache" "$SCR/tmp"
if [ "${CODEBASE_CLUSTER}" = "orchard" ]; then
  bash "${SD}/scripts/ensure_torch_dist_local.sh"
fi
cd "${SD}"
echo "=== ARM=${ARM} RUN=${CODEBASE_RUN_ID} CLUSTER=${CODEBASE_CLUSTER} on $(hostname) (ckpt/traj: ${NODE_RUN_DIR}) ==="
exec bash "${LAUNCHER}"
