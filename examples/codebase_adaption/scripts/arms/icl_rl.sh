#!/usr/bin/env bash
# 7. in-context learning + RL: no memory, no WRITE; finished issues stay in context, FIFO-evicted per issue (64k window, 32k reserve).
# Reproduces scripts/train_4b_v3nocurr_icl_fifo64k.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/icl_rl.sh            (see examples/codebase_adaption/README.md)
ARM=icl_rl
SD_="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export CODEBASE_INNER_SCRIPT="${SD_}/run_codebase_adaption_qwen3.5_4B_icl.sh"
export CODEBASE_ICL_MAX_TOKENS=65536 CODEBASE_ICL_RESERVE_TOKENS=32768
export CODEBASE_SEQ_LEN=65536 CODEBASE_CP=4 CODEBASE_MAX_TOK_PER_GPU=16384
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT:-350}"
export CODEBASE_ACT_EXPLORE_BETA=0
unset SD_
# Switches this arm leaves unset (common.sh would otherwise fill the co-train default):
ARM_UNSET="CODEBASE_WRITE_REWARD_MODE CODEBASE_WRITE_WINDOW CODEBASE_WRITE_FORMAT_BONUS CODEBASE_WRITE_PROMPT_V3 CODEBASE_WRITE_THINKING"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
