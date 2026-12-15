#!/usr/bin/env bash
# Supervisor for the gridpath RIME training (train_4b_rime.sh) on a held allocation (2026-11-25, shaped like
# heldout_prep/runcod/supervise_COD.sh): when the training step exits, clean the node and relaunch the same run;
# the relaunch resumes from the latest checkpoint (normal miles resume: tracker + 1, optimizer/RNG/data offset).
# Checkpoints go to the node's local /scratch (group_data is 95% full; a 4B checkpoint is ~67G), every step;
# the HF export of each saved step goes to group_data. Copy the latest /scratch checkpoint to group_data before
# the allocation ends.
#   cd /home/qixinx && setsid nohup bash miles/examples/gridpath/supervise_rime_48k.sh <JOBID> <RUN_ID> \
#       >> miles/examples/gridpath/logs/train/supervise_<RUN_ID>.log 2>&1 < /dev/null &
cd /home/qixinx || exit 1
JOB="${1:?usage: supervise_rime_48k.sh <JOBID> <RUN_ID>}"
RUN="${2:?usage: supervise_rime_48k.sh <JOBID> <RUN_ID>}"
GP=/home/qixinx/miles/examples/gridpath
LOG=$GP/logs/train/$RUN.console.log
export CODEBASE_RUN_ID=$RUN
export CODEBASE_WANDB_RUN_ID=$RUN
export CODEBASE_SAVE_DIR=/scratch/qixinx/gridpath_runs/$RUN/ckpt
export CODEBASE_SAVE_HF=/data/group_data/rl/yuxiaoq/qixinx/gridpath_runs/$RUN/hf/iter_{rollout_id}
export CODEBASE_SAVE_INTERVAL=1   # every step (2026-11-25: an OOM in step 1's training lost 2.3 h with no checkpoint yet)
export CODEBASE_EXTRA_BIND=/scratch
# 48K context (2026-12-07): sequence split over 2 GPUs (CP2), 24K tokens per GPU; probe peak 96.2G of 97.9G
export GRIDPATH_BUDGET=49152 CODEBASE_CP=2 CODEBASE_MAX_TOK_PER_GPU=24576
# step 1 of gridpath-4b-rime-1125 hit a fragmentation OOM in backward (46.6G allocated, 18.5G reserved but unused);
# allocator options for the Megatron train actors only; expandable_segments is refused by TorchMemorySaver (colocate
# offload), so: no splitting of large cached blocks (they can be freed and retried on OOM) + proactive cache GC
export CODEBASE_TRAIN_ALLOC_CONF=max_split_size_mb:512,garbage_collection_threshold:0.8
# training step memory: 700G fits the RTX_PRO_6000 rl nodes (773000M each) and leaves room for small side steps;
# v5-16 (2051000M) ran with 900G until 2026-11-25
CK=$CODEBASE_SAVE_DIR
LAST=$(( ${CODEBASE_NUM_ROLLOUT:-200} - 1 ))
STEP_PAT="^srun --overlap --jobid=$JOB -J gridrime"
tracker () { timeout 90 srun --overlap --jobid=$JOB -n1 --cpus-per-task=1 --mem=2G cat $CK/latest_checkpointed_iteration.txt 2>/dev/null | tr -dc 0-9; }
cleanup () {
  timeout 180 srun --overlap --jobid=$JOB -n1 --cpus-per-task=2 --mem=8G bash -c '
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
  echo "=== $(date +%m-%d\ %H:%M) launch $i (job $JOB, run $RUN, tracker=${t:-none})"
  cd /home/qixinx; t0=$(date +%s)
  srun --overlap --jobid=$JOB -J gridrime -n1 --gres=gpu:8 --cpus-per-task=64 --mem=${GRIDRIME_STEP_MEM:-700G} \
    bash $GP/train_4b_rime_48k.sh >> $LOG 2>&1 < /dev/null
  rc=$?; dt=$(( $(date +%s) - t0 ))
  echo "=== $(date +%m-%d\ %H:%M) step exited rc=$rc after ${dt}s (tracker=$(tracker))"
  [ "$rc" = "0" ] && { echo "=== clean exit (finished); stopping"; exit 0; }
  cleanup
  if [ "$dt" -lt 300 ]; then echo "  failed at startup; backing off 10 min"; sleep 600; else sleep 30; fi
done
echo "=== out of retries"
