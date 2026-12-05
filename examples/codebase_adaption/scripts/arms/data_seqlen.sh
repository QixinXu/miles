#!/usr/bin/env bash
# 8b. data ablation, sequence length: each 6+6 episode split into two 3+3 episodes (batch 4 keeps issues per step).
# Reproduces scripts/train_4b_v3nocurr_explore_gwin_think_3p3.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/data_seqlen.sh            (see examples/codebase_adaption/README.md)
ARM=data_seqlen
export CODEBASE_PROMPT_DATA="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/data/swesmith_episodes_v3_3p3.jsonl"
export CODEBASE_ROLLOUT_BATCH_SIZE=4
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT:-350}"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
