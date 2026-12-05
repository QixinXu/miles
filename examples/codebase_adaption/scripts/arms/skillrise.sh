#!/usr/bin/env bash
# 9b. baseline SkillRise (arXiv 2607.26784): discounted K=3 downstream WRITE return, SkillRise prompts, no std normalization, no exploration, no KL.
# Reproduces scripts/train_4b_v3nocurr_skillrise_k3.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/skillrise.sh            (see examples/codebase_adaption/README.md)
ARM=skillrise
export CODEBASE_WRITE_REWARD_MODE=skillrise CODEBASE_WRITE_WINDOW=3 CODEBASE_SKILLRISE_GAMMA=0.6
export CODEBASE_PROMPT_SET=skillrise
export CODEBASE_ACT_EXPLORE_BETA=0 CODEBASE_KL=0
export CODEBASE_TRAIN_EXTRA_ARGS="${CODEBASE_TRAIN_EXTRA_ARGS:+${CODEBASE_TRAIN_EXTRA_ARGS} }--disable-grpo-std-normalization --eps-clip 0.2 --eps-clip-high 0.2"
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT:-350}"
# Switches this arm leaves unset (common.sh would otherwise fill the co-train default):
ARM_UNSET="CODEBASE_WRITE_FORMAT_BONUS"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
