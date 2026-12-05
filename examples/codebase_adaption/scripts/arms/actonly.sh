#!/usr/bin/env bash
# 3. act-only: WRITE still runs and its memory is used, but WRITE samples are not trained. Exploration on.
# Reproduces scripts/train_4b_v3nocurr_explore_actonly_think.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/actonly.sh            (see examples/codebase_adaption/README.md)
ARM=actonly
export CODEBASE_TRAIN_ACT_ONLY=1
# Switches this arm leaves unset (common.sh would otherwise fill the co-train default):
ARM_UNSET="CODEBASE_WRITE_REWARD_MODE"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
