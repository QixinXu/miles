#!/usr/bin/env bash
# Offline evaluation of a model on gridpath chains, on one full GPU node.
#
# Starts one sglang server per GPU (tp=1: a 4B model fits on one card) inside the miles SIF,
# waits for it, then runs offline_eval.py for each requested arm against the same server
# (arms run concurrently). Run it inside the allocation, e.g.
#
#   srun --overlap --jobid=<JOB> -n1 --gres=gpu:8 --cpus-per-task=128 --mem=0 \
#     bash examples/gridpath/launch_offline_eval.sh
#
# Env (defaults in brackets):
#   CKPT [/data/user_data/qixinx/Qwen3.5-4B]   MODEL_TAG [qwen35_4b]
#   DATA [examples/gridpath/data/reference36.jsonl]   IDS [the 12 reference grids of the shared runs]
#   ARMS ["independent carry"]   TURNS [15]   CHAINS [3]   BUDGET [65536]
#   DP [8 servers, one per GPU]   PORT [30000 = first port]   OUT_ROOT [/data/user_data/qixinx/gridpath_runs]   RUN_NAME [<MODEL_TAG>_<date>]
#   EXTRA [extra offline_eval.py run flags]
#   VARIANTS [unset]: more runs on the same servers at the same time, each NAME given as
#     VARIANT_<NAME>="<arm>|<extra run flags>" and written to $OUT/<NAME> (ARMS="" runs only these)
#   logs/<RUN_NAME>.env, if present, is sourced after these defaults (overrides)
#   DATA_SYN [unset]  ARMS_SYN TURNS_SYN CHAINS_SYN IDS_SYN: optional second dataset, written to $OUT/syn
set -euo pipefail
unset SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE REQUESTS_CA_BUNDLE NODE_EXTRA_CA_CERTS GIT_SSL_CAINFO PIP_CERT

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="${MILES_SIF:-/data/user_data/qixinx/images/miles_dev-202606081341.sif}"
CKPT="${CKPT:-/data/user_data/qixinx/Qwen3.5-4B}"
MODEL_TAG="${MODEL_TAG:-qwen35_4b}"
DATA="${DATA:-$HERE/data/reference36.jsonl}"
IDS="${IDS-ref-g6,ref-g7,ref-g12,ref-g13,ref-g14,ref-g15,ref-g16,ref-g17,ref-g24,ref-g25,ref-g34,ref-g35}"
ARMS="${ARMS-independent carry}"
TURNS="${TURNS:-15}"
CHAINS="${CHAINS:-3}"
BUDGET="${BUDGET:-65536}"
DP="${DP:-8}"
PORT="${PORT:-30000}"
OUT_ROOT="${OUT_ROOT:-/data/user_data/qixinx/gridpath_runs}"
RUN_NAME="${RUN_NAME:-${MODEL_TAG}_$(date +%m%d_%H%M)}"
EXTRA="${EXTRA:-}"
OUT="$OUT_ROOT/$RUN_NAME"
LOGDIR="$HERE/logs/$RUN_NAME"
mkdir -p "$OUT" "$LOGDIR"
# settings changed after a watcher was started with its environment: optional overrides in
# logs/<RUN_NAME>.env (sourced here, e.g. ARMS="independent carry memory")
if [ -f "$HERE/logs/$RUN_NAME.env" ]; then source "$HERE/logs/$RUN_NAME.env"; fi
echo "[launch] host $(hostname)  run $RUN_NAME  arms ${ARMS:-none}  variants ${VARIANTS:-none}  out $OUT  logs $LOGDIR" | tee "$LOGDIR/launch.log"

# One sglang server per GPU (ports PORT..PORT+DP-1). offline_eval.py sends every request of a chain
# to the same server, so its growing context stays in that server's prefix cache (sglang's own
# --dp-size router balances requests across replicas and would lose the cache hits).
SGL_PIDS=()
URLS=""
for i in $(seq 0 $((DP - 1))); do
  P=$((PORT + i))
  apptainer exec --nv --env CUDA_VISIBLE_DEVICES="$i" --env SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    "$SIF" python -m sglang.launch_server \
      --model-path "$CKPT" --served-model-name "$MODEL_TAG" \
      --tp 1 --host 127.0.0.1 --port "$P" \
      --mem-fraction-static 0.85 --trust-remote-code \
    > "$LOGDIR/sglang_$i.log" 2>&1 &
  SGL_PIDS+=($!)
  URLS="${URLS:+$URLS,}http://127.0.0.1:$P"
done
trap 'kill ${SGL_PIDS[*]} 2>/dev/null || true' EXIT

for i in $(seq 0 $((DP - 1))); do
  P=$((PORT + i))
  for t in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$P/health" > /dev/null; then break; fi
    if ! kill -0 "${SGL_PIDS[$i]}" 2>/dev/null; then echo "[launch] sglang $i died; see $LOGDIR/sglang_$i.log"; exit 1; fi
    sleep 10
  done
  curl -sf "http://127.0.0.1:$P/health" > /dev/null || { echo "[launch] sglang $i not healthy after 30 min"; exit 1; }
done
echo "[launch] $DP sglang servers up at $(date +%H:%M:%S): $URLS" | tee -a "$LOGDIR/launch.log"
echo "$URLS" > "$LOGDIR/urls.txt"

PIDS=()
run_arm() {  # run_arm <tag> <data> <ids> <arm> <turns> <chains> <out>
  local tag=$1 data=$2 ids=$3 arm=$4 turns=$5 chains=$6 out=$7
  apptainer exec --env SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt "$SIF" \
    python "$HERE/offline_eval.py" run --data "$data" ${ids:+--ids "$ids"} --arm "$arm" \
      --turns "$turns" --chains "$chains" --budget "$BUDGET" \
      --url "$URLS" --tokenizer "$CKPT" --out "$out" $EXTRA \
    > "$LOGDIR/${tag}_$arm.log" 2>&1 &
  PIDS+=($!)
  echo "[launch] $tag arm $arm pid $! -> $LOGDIR/${tag}_$arm.log" | tee -a "$LOGDIR/launch.log"
}
RC=0
for ARM in $ARMS; do run_arm main "$DATA" "$IDS" "$ARM" "$TURNS" "$CHAINS" "$OUT"; done
EXTRA_MAIN="$EXTRA"
for V in ${VARIANTS:-}; do
  SPEC_NAME="VARIANT_$V"
  SPEC="${!SPEC_NAME}"
  echo "[launch] variant $V: $SPEC" | tee -a "$LOGDIR/launch.log"
  EXTRA="$EXTRA_MAIN ${SPEC#*|}"
  run_arm "$V" "$DATA" "$IDS" "${SPEC%%|*}" "$TURNS" "$CHAINS" "$OUT/$V"
done
EXTRA="$EXTRA_MAIN"
for p in "${PIDS[@]}"; do wait "$p" || RC=$?; done
if [ -n "$ARMS" ]; then
  apptainer exec "$SIF" python "$HERE/offline_eval.py" report "$OUT" | tee "$LOGDIR/report.txt"
fi
for V in ${VARIANTS:-}; do
  apptainer exec "$SIF" python "$HERE/offline_eval.py" report "$OUT/$V" | tee "$LOGDIR/report_$V.txt" || true
done
# optional second dataset (e.g. synthetic grids), run after the main one so long contexts do not
# crowd the KV cache; reported separately from $OUT/syn
if [ -n "${DATA_SYN:-}" ]; then
  PIDS=()
  for ARM in ${ARMS_SYN:-$ARMS}; do
    run_arm syn "$DATA_SYN" "${IDS_SYN:-}" "$ARM" "${TURNS_SYN:-$TURNS}" "${CHAINS_SYN:-$CHAINS}" "$OUT/syn"
  done
  for p in "${PIDS[@]}"; do wait "$p" || RC=$?; done
  apptainer exec "$SIF" python "$HERE/offline_eval.py" report "$OUT/syn" | tee "$LOGDIR/report_syn.txt"
fi
echo "[launch] done rc=$RC at $(date +%H:%M:%S)" | tee -a "$LOGDIR/launch.log"
exit $RC
