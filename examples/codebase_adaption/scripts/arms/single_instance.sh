#!/usr/bin/env bash
# 6. single-instance: one issue per sample, no memory, no WRITE (plain single-problem GRPO).
# Reproduces scripts/train_4b_single_issue_grpo.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/single_instance.sh            (see examples/codebase_adaption/README.md)
ARM=single_instance
# CODEBASE_SINGLE_ISSUE_PROMPT is read by Continual Learning Bench (racktic/main >= 765a0a9).
export CODEBASE_SKIP_WRITE=1 CODEBASE_SINGLE_ISSUE_PROMPT=1
export CODEBASE_PROMPT_DATA="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/data/swesmith_issues_v3_flat.jsonl"
export CODEBASE_ROLLOUT_BATCH_SIZE=24 CODEBASE_N_SAMPLES=8 CODEBASE_SGLANG_CONCURRENCY=2
# Switches this arm leaves unset (common.sh would otherwise fill the co-train default):
ARM_UNSET="CODEBASE_WRITE_REWARD_MODE CODEBASE_WRITE_WINDOW CODEBASE_WRITE_FORMAT_BONUS CODEBASE_WRITE_PROMPT_V3 CODEBASE_WRITE_THINKING CODEBASE_ACT_EXPLORE_BETA"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
