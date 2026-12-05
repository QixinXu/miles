#!/usr/bin/env bash
# 4. act-only without exploration.
# Reproduces scripts/train_4b_v3nocurr_actonly_think.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/actonly_noexplore.sh            (see examples/codebase_adaption/README.md)
ARM=actonly_noexplore
export CODEBASE_TRAIN_ACT_ONLY=1
# Switches this arm leaves unset (common.sh would otherwise fill the co-train default):
ARM_UNSET="CODEBASE_WRITE_REWARD_MODE CODEBASE_WRITE_WINDOW CODEBASE_WRITE_FORMAT_BONUS CODEBASE_ACT_EXPLORE_BETA"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
