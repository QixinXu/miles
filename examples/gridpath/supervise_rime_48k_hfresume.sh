#!/usr/bin/env bash
# 2026-12-12 变体(supervise_rime_48k.sh 的副本, 原脚本未改): 用于「从 HF 权重还原后的续训」。
# 为什么需要: convert_hf_to_torch_dist 产出的 release ckpt 内部存的 iteration=1, 而 miles 推导起始步
# 用的是 ckpt 内部的 iteration, 不是 latest_checkpointed_iteration.txt。只要 tracker 仍是还原点
# (HFRESUME_ITER, 默认 25), 本地就还没有带正确 iteration 的新 ckpt, 这时每次拉起都必须显式带
# --no-load-optim --no-load-rng --start-rollout-id <ITER+1>; 一旦存出 iter_<ITER+1>(内部 iteration 正确),
# 后续拉起就回到 miles 的原生推导(tracker+1), 不再带这些 flag。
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
# CP 2->4 + 每卡 token 24576->12288(用户 12-12 批准): 容量 12288*4=49152 不变(仍是一条完整 48K 序列),
# 每卡激活显存约减半以躲开 fla 反向的 Triton OOM(step 26 连崩两次)。loss 对 CP 划分无关, 数学上不改结果。
# 代价: DP 2->1, 训练阶段约慢一倍, 但训练只占单步 82 分钟里的 73 秒(train_wait 占 98.5%), 整步只多约 1 分钟。
export GRIDPATH_BUDGET=49152 CODEBASE_CP="${CODEBASE_CP:-4}" CODEBASE_MAX_TOK_PER_GPU="${CODEBASE_MAX_TOK_PER_GPU:-12288}"
# step 1 of gridpath-4b-rime-1125 hit a fragmentation OOM in backward (46.6G allocated, 18.5G reserved but unused);
# allocator options for the Megatron train actors only; expandable_segments is refused by TorchMemorySaver (colocate
# offload), so: no splitting of large cached blocks (they can be freed and retried on OOM) + proactive cache GC
export CODEBASE_TRAIN_ALLOC_CONF=max_split_size_mb:512,garbage_collection_threshold:0.8
# explore judge 模型(用户 12-12 定 gpt-5.1): 原 gpt-5-mini 被 OpenAI 下线, judge 全 404 导致 ACT n=0。
# gpt-5.1 走 gridpath_judge.py 的 reasoning 分支(max_completion_tokens + reasoning_effort)。
export GRIDPATH_JUDGE_MODEL="${GRIDPATH_JUDGE_MODEL:-gpt-5.1}"
# training step memory: 700G fits the RTX_PRO_6000 rl nodes (773000M each) and leaves room for small side steps;
# v5-16 (2051000M) ran with 900G until 2026-11-25
CK=$CODEBASE_SAVE_DIR
HFRESUME_ITER="${HFRESUME_ITER:-25}"   # HF 还原点; tracker 仍等于它就说明还没存出新 ckpt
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
  # tracker 仍停在 HF 还原点 => 本地没有内部 iteration 正确的 ckpt, 必须显式指定起始步
  if [ "${t:-}" = "$HFRESUME_ITER" ]; then
    export CODEBASE_TRAIN_EXTRA_ARGS="--no-load-optim --no-load-rng --start-rollout-id $(( HFRESUME_ITER + 1 ))"
    echo "=== $(date +%m-%d\ %H:%M) launch $i (job $JOB, run $RUN, tracker=${t:-none}) [HF 还原点: $CODEBASE_TRAIN_EXTRA_ARGS]"
  else
    unset CODEBASE_TRAIN_EXTRA_ARGS
    echo "=== $(date +%m-%d\ %H:%M) launch $i (job $JOB, run $RUN, tracker=${t:-none}) [原生续训]"
  fi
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
