#!/usr/bin/env bash
# 2026-12-12: 把 HF Racktic/grid-qwen35-ckpt/gridpath-4b-rime48k-1207/iter_<7位>(HF safetensors)
# 下回节点本地 /scratch, 转成 Megatron torch_dist, 摆成 miles 续训布局:
#   ckpt/iter_<7位>/*  +  ckpt/latest_checkpointed_iteration.txt = <iter>
# 上一轮作业(11372977)结束后 /scratch 被清, iter_25 的 optimizer/RNG/数据偏移已不存在,
# HF 上只有权重 => 这是权重续训(首次拉起须 --no-load-optim --no-load-rng), 数据偏移从 0 重开(用户 12-12 同意)。
# 需 8 卡; 在持节点的作业里跑:
#   srun --overlap --jobid=<JOB> -N1 -n1 --gres=gpu:8 --cpus-per-task=32 --mem=200G \
#     bash /home/qixinx/miles/examples/gridpath/restore_from_hf_48k.sh 25
set -uo pipefail
ITER="${1:?usage: restore_from_hf_48k.sh <iter, e.g. 25>}"; ITER7=$(printf "%07d" "$ITER")
RUN=gridpath-4b-rime48k-1207
REPO=Racktic/grid-qwen35-ckpt
SUB="$RUN/iter_${ITER7}"
BASE=/scratch/qixinx/gridpath_runs/$RUN
CK=$BASE/ckpt
STAGE=$BASE/_hf_stage
DST=$BASE/_td_stage
SIF=/data/user_data/qixinx/images/miles_dev-202606081341.sif

unset SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE REQUESTS_CA_BUNDLE
export HF_TOKEN=$(grep -m1 '^HF_TOKEN=' /home/qixinx/miles/.env | cut -d= -f2- | tr -d "\"'")
[ -n "$HF_TOKEN" ] || { echo "FATAL: 没有 HF_TOKEN"; exit 1; }
[ -e "$CK/latest_checkpointed_iteration.txt" ] && { echo "FATAL: $CK 已有 tracker, 不覆盖"; exit 1; }
mkdir -p "$STAGE" "$CK" /scratch/qixinx/hf_home || exit 1
echo "=== $(date '+%m-%d %H:%M:%S') on $(hostname): 下载 $SUB → $STAGE"
[ -f /home/qixinx/apps/apptainer/env.sh ] && source /home/qixinx/apps/apptainer/env.sh
export APPTAINERENV_HF_TOKEN="$HF_TOKEN" APPTAINERENV_HF_HOME=/scratch/qixinx/hf_home

apptainer exec --bind /data,/home/qixinx,/scratch "$SIF" python3 - "$STAGE" "$SUB" "$REPO" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
stage, sub, repo = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo, allow_patterns=[f"{sub}/*"], local_dir=stage,
                  token=os.environ["HF_TOKEN"], max_workers=16)
print("download done")
PY
rc=$?; [ $rc -eq 0 ] || { echo "FATAL: 下载失败 rc=$rc"; exit 1; }
SRC=$STAGE/$SUB
[ -f "$SRC/config.json" ] || { echo "FATAL: $SRC 不是有效 HF 目录"; exit 1; }
echo "  下载产物: $(du -sh "$SRC" | cut -f1)"; ls "$SRC" | sed 's/^/    /'

echo "=== $(date '+%m-%d %H:%M:%S') HF → torch_dist ($DST)"
rm -rf "$DST"; mkdir -p "$DST" || exit 1
export APPTAINERENV_PYTHONPATH=/root/Megatron-LM
apptainer exec --nv --bind /data,/home/qixinx,/scratch "$SIF" bash -c '
set -uo pipefail
cd /home/qixinx/miles
source scripts/models/qwen3.5-4B.sh
torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" --hf-checkpoint "'"$SRC"'" --save "'"$DST"'"
' 2>&1 | tail -40
rc=${PIPESTATUS[0]}
echo "=== convert rc=$rc $(date '+%m-%d %H:%M:%S')"
[ $rc -eq 0 ] || { echo "FATAL: 转换失败"; exit 1; }
echo "  转换产物:"; ls -la "$DST" | sed 's/^/    /'

# convert 产物通常是 DST/iter_0000000/* + DST/latest_checkpointed_iteration.txt
SRCIT=$(ls -d "$DST"/iter_* 2>/dev/null | head -1)
if [ -n "$SRCIT" ]; then
  echo "=== 摆布局: $SRCIT → $CK/iter_${ITER7}"
  mv "$SRCIT" "$CK/iter_${ITER7}" || exit 1
else
  echo "=== 摆布局: $DST 内容 → $CK/iter_${ITER7} (转换器直接平铺)"
  mkdir -p "$CK/iter_${ITER7}" || exit 1
  for f in "$DST"/* "$DST"/.metadata; do
    b=$(basename "$f"); [ "$b" = latest_checkpointed_iteration.txt ] && continue
    [ -e "$f" ] || continue
    mv "$f" "$CK/iter_${ITER7}/" || exit 1
  done
fi
# 转换器(convert_hf_to_torch_dist.py)输出的是 Megatron 的 release 布局: DST/release/{.metadata,*.distcp}。
# 上面的平铺分支会把整个 release/ 搬进 iter_<7位>/, 而 Megatron 要求分片直接位于 iter_<7位>/ 下,
# 所以这里把它提升一层(2026-12-12 首次使用时踩到)。
if [ -d "$CK/iter_${ITER7}/release" ]; then
  echo "=== 提升 release/ 一层"
  for f in "$CK/iter_${ITER7}/release"/* "$CK/iter_${ITER7}/release"/.[!.]*; do
    [ -e "$f" ] || continue; mv "$f" "$CK/iter_${ITER7}/" || exit 1
  done
  rmdir "$CK/iter_${ITER7}/release" || exit 1
fi
echo "$ITER" > "$CK/latest_checkpointed_iteration.txt" || exit 1
echo "tracker=$(cat "$CK/latest_checkpointed_iteration.txt")"
ls -la "$CK/iter_${ITER7}" | head -20 | sed 's/^/    /'
du -sh "$CK/iter_${ITER7}"
rm -rf "$DST" "$STAGE"
echo "RESULT OK $(date '+%m-%d %H:%M:%S')"
