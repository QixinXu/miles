#!/usr/bin/env bash
# 8a. data ablation, curriculum: same 6+6 episodes with the issue order shuffled inside each repo segment.
# Reproduces scripts/train_4b_v3nocurr_explore_gwin_think_shuf6p6.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/data_curriculum.sh            (see examples/codebase_adaption/README.md)
ARM=data_curriculum
export CODEBASE_PROMPT_DATA="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/data/swesmith_episodes_v3_shuf6p6.jsonl"
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT:-350}"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
