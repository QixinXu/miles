#!/usr/bin/env bash
# 2026-12-13 Supervisor for 6x6 + 32K RIME training with abs_gain ACT advantage (Scheme 1).
# Usage:
#   cd /home/qixinx && setsid nohup bash miles/examples/gridpath/supervise_rime_6x6_32k.sh <JOBID> <RUN_ID> \
#       >> miles/examples/gridpath/logs/train/supervise_<RUN_ID>.log 2>&1 < /dev/null &
unset SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE REQUESTS_CA_BUNDLE NODE_EXTRA_CA_CERTS GIT_SSL_CAINFO PIP_CERT
cd /home/qixinx || exit 1
JOB="${1:?usage: supervise_rime_6x6_32k.sh <JOBID> <RUN_ID>}"
RUN="${2:?usage: supervise_rime_6x6_32k.sh <JOBID> <RUN_ID>}"
GP=/home/qixinx/miles/examples/gridpath
LOG=$GP/logs/train/$RUN.console.log

export CODEBASE_RUN_ID=$RUN
export CODEBASE_WANDB_RUN_ID=$RUN
export CODEBASE_SAVE_DIR=/scratch/qixinx/gridpath_runs/$RUN/ckpt
export CODEBASE_SAVE_HF=off
export CODEBASE_SAVE_INTERVAL="${CODEBASE_SAVE_INTERVAL:-4}"
export CODEBASE_EVAL_INTERVAL="${CODEBASE_EVAL_INTERVAL:-8}"
export CODEBASE_EXTRA_BIND=/scratch

# 6x6 dataset + 32K budget, TP=2, CP=1 (zero OOM on RTX_PRO_6000)
export CODEBASE_PROMPT_DATA="$GP/data/train_streams_6x6.jsonl"
export CODEBASE_EVAL_PROMPT_DATA="$GP/data/heldout_streams_6x6.jsonl"
export GRIDPATH_BUDGET=32768
export GRIDPATH_TURNS=8
export CODEBASE_TP=2
export CODEBASE_CP=1
export CODEBASE_MAX_TOK_PER_GPU=32768
export CODEBASE_TRAIN_ALLOC_CONF=max_split_size_mb:512,garbage_collection_threshold:0.8

# Explore judge (gpt-5.1 with reasoning_effort=none in gridpath_judge.py)
export GRIDPATH_JUDGE_MODEL="${GRIDPATH_JUDGE_MODEL:-gpt-5.1}"

# Scheme 1: opt-in abs_gain ACT advantage (no cross-level sibling norm; WRITE stays stock GRPO)
export GRIDPATH_ACT_ADV_MODE="${GRIDPATH_ACT_ADV_MODE:-abs_gain}"
export GRIDPATH_ACT_GAIN_SCALE="${GRIDPATH_ACT_GAIN_SCALE:-3.0}"
export GRIDPATH_ACT_VALID_NO_IMPROVE="${GRIDPATH_ACT_VALID_NO_IMPROVE:-0.0}"
export GRIDPATH_ACT_INVALID_PENALTY="${GRIDPATH_ACT_INVALID_PENALTY:- -0.3}"
export GRIDPATH_ACT_INVALID_PENALTY="${GRIDPATH_ACT_INVALID_PENALTY# }"

CK=$CODEBASE_SAVE_DIR
LAST=$(( ${CODEBASE_NUM_ROLLOUT:-200} - 1 ))
STEP_PAT="^srun --overlap --jobid=$JOB -N1 -n1 -J gp6x6"
tracker () { timeout 90 srun --overlap --jobid=$JOB -N1 -n1 --cpus-per-task=1 --mem=2G cat $CK/latest_checkpointed_iteration.txt 2>/dev/null | tr -dc 0-9; }
cleanup () {
  timeout 180 srun --overlap --jobid=$JOB -N1 -n1 --cpus-per-task=2 --mem=8G bash -c '
    pkill -f "[s]glang"; pkill -f "[r]ay::"; pkill -f "[r]aylet"; pkill -f "[g]cs_server"; sleep 20
    for k in $(seq 1 30); do
      m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk "{s+=\$1} END {print s+0}")
      [ "${m:-9999}" -lt 2000 ] && break; sleep 10
    done; echo "  GPU memory ${m}MiB"' 2>&1 | grep -v "^srun"; }

if pgrep -f "$STEP_PAT" >/dev/null; then
  echo "=== $(date +%m-%d\ %H:%M) a training step is already running; waiting for it"
  while pgrep -f "$STEP_PAT" >/dev/null; do sleep 60; done
  echo "=== $(date +%m-%d\ %H:%M) that step ended (tracker=$(tracker))"; cleanup; sleep 30
fi
for i in $(seq 1 20); do
  [ -n "$(squeue -h -j $JOB -t R -o %i 2>/dev/null)" ] || { echo "=== $(date +%m-%d\ %H:%M) job $JOB is gone; stopping"; exit 0; }
  t=$(tracker)
  [[ "$t" =~ ^[0-9]+$ ]] && [ "$t" -ge $LAST ] && { echo "=== $(date +%m-%d\ %H:%M) tracker=$t reached $LAST; done"; exit 0; }
  echo "=== $(date +%m-%d\ %H:%M) launch $i (job $JOB, run $RUN, tracker=${t:-none}, mode=$GRIDPATH_ACT_ADV_MODE scale=$GRIDPATH_ACT_GAIN_SCALE inv=$GRIDPATH_ACT_INVALID_PENALTY)"
  cd /home/qixinx; t0=$(date +%s)
  srun --overlap --jobid=$JOB -N1 -n1 -J gp6x6 --gres=gpu:8 --cpus-per-task=64 --mem=${GRIDRIME_STEP_MEM:-700G} \
    bash $GP/train_4b_rime_48k.sh >> $LOG 2>&1 < /dev/null
  rc=$?; dt=$(( $(date +%s) - t0 ))
  echo "=== $(date +%m-%d\ %H:%M) step exited rc=$rc after ${dt}s (tracker=$(tracker))"
  [ "$rc" = "0" ] && { echo "=== clean exit (finished); stopping"; exit 0; }
  cleanup
  if [ "$dt" -lt 300 ]; then echo "  failed at startup; backing off 10 min"; sleep 600; else sleep 30; fi
done
echo "=== out of retries"
